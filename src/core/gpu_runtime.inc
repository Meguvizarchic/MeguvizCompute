/* Included in the implementation namespace, after opaque object definitions. */
#if defined(__ANDROID__)
MgcStatus wait_fd(int fd, uint64_t timeout_ns)
{
    if (fd == -1) return MGC_SUCCESS;
    if (fd < -1) return MGC_INVALID_ARGUMENT;
    const auto start = std::chrono::steady_clock::now();
    bool first = true;
    for (;;) {
        int timeout_ms = -1;
        if (timeout_ns != UINT64_MAX) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
            const uint64_t elapsed_ns = elapsed > 0 ? uint64_t(elapsed) : 0;
            if (timeout_ns && elapsed_ns >= timeout_ns) {
                if (!first) return MGC_TIMEOUT;
                timeout_ms = 0;
            } else {
                const uint64_t left = timeout_ns ? timeout_ns - elapsed_ns : 0;
                const uint64_t ms = left / 1000000 + (left % 1000000 != 0);
                timeout_ms = int(std::min<uint64_t>(ms, INT32_MAX));
            }
        }
        first = false;
        const int status = meguviz_compute_detail::sync_file_wait(fd, timeout_ms);
        if (status == 0) return MGC_SUCCESS;
        if (status == -2) return MGC_PRODUCER_FAILED;
        if (status == 2) return MGC_BUSY;
        if (status != 1) return MGC_INTERNAL_ERROR;
        if (!timeout_ns || timeout_ns == UINT64_MAX) return MGC_TIMEOUT;
        // Continue if the platform capped a much longer requested timeout.
    }
}
#endif
struct ScopedLeaseCall {
    MgcLease *lease;
    explicit ScopedLeaseCall(MgcLease *value):lease(value) { mgc_lease_retain(lease); }
    ~ScopedLeaseCall() { mgc_lease_release(lease); }
};
#if MGC_HAVE_NCNN && NCNN_VULKAN && defined(__ANDROID__)
MgcLease *detach_external_status_locked(MgcResource *r, MgcStatus ready)
{
    if (r->external_access_state != 2 && r->external_access_state != 3) return nullptr;
    if (ready == MGC_PRODUCER_FAILED && r->external_access_state == 3) {
        r->content_invalid = true; r->content_failure = MGC_PRODUCER_FAILED;
        r->producer_guard = 3;
    }
    // A failed fence is not sufficient proof of physical retirement. Retain
    // the exact fd, lease pin and backing for both readers and producers.
    if (ready != MGC_SUCCESS) return nullptr;
    if (r->producer_guard == 1 || r->producer_guard == 3) return nullptr;
    if (r->external_access_fd >= 0) close(r->external_access_fd);
    r->external_access_fd = -1;
    if (r->external_access_state == 3 && r->external_access_lease) {
        if (r->external_access_lease->acquire_fd >= 0) {
            close(r->external_access_lease->acquire_fd);
            r->external_access_lease->acquire_fd = -1;
        }
        r->external_access_lease->desc.dependency_kind = MGC_DEPENDENCY_READY;
    }
    r->external_access_state = 0;
    r->producer_guard = 0;
    auto *pin = r->external_access_lease;
    r->external_access_lease = nullptr;
    return pin;
}
MgcLease *detach_external_ready_locked(MgcResource *r)
{
    if (r->external_access_state != 2 && r->external_access_state != 3) return nullptr;
    return detach_external_status_locked(r, wait_fd(r->external_access_fd, 0));
}
void reap_external_ready(MgcResource *r)
{
    int copy = -1;
    uint64_t generation = 0;
    uint32_t state = 0;
    MgcLease *pin = nullptr;
    {
        std::unique_lock<std::mutex> lock(r->mutex, std::try_to_lock);
        if (!lock.owns_lock() || (r->external_access_state != 2 && r->external_access_state != 3)) return;
        // A closed or quarantined guarded cleanup gate cannot be detached;
        // avoid caller-side fd syscalls. The worker independently probes the
        // producer so a confirmed error is still propagated promptly.
        if (r->producer_guard == 1 || r->producer_guard == 3) return;
        state = r->external_access_state; generation = r->external_access_generation;
        if (r->external_access_fd >= 0) {
            copy = dup(r->external_access_fd);
            if (copy < 0) return;
        }
    }
    const auto status = wait_fd(copy, 0);
    if (copy >= 0) close(copy);
    {
        std::unique_lock<std::mutex> lock(r->mutex, std::try_to_lock);
        if (lock.owns_lock() && r->external_access_generation == generation && r->external_access_state == state)
            pin = detach_external_status_locked(r, status);
    }
    if (pin) mgc_lease_release(pin);
}
MgcStatus reserve_external_locked(MgcLease *lease, int32_t *out)
{
    auto *r = lease->resource;
    if (!r->ahb) return MGC_UNSUPPORTED_CAPABILITY;
    if (r->content_invalid) return r->content_failure;
    if (r->maps || r->in_flight || r->ownership_uncertain || r->external_transition || r->external_access_state || !r->externally_owned)
        return MGC_BUSY;
    if (lease->acquire_fd >= 0)
    {
        auto ready = wait_fd(lease->acquire_fd, 0);
        if (ready) return ready == MGC_TIMEOUT ? MGC_BUSY : ready;
        close(lease->acquire_fd); lease->acquire_fd = -1;
        lease->desc.dependency_kind = MGC_DEPENDENCY_READY;
    }
    if (r->external_access_generation == UINT64_MAX) return MGC_BACKPRESSURE;
    int fd = r->release_fd < 0 ? -1 : dup(r->release_fd);
    if (r->release_fd >= 0 && fd < 0) return MGC_INTERNAL_ERROR;
    mgc_lease_retain(lease);
    r->external_access_lease = lease;
    r->external_access_state = 1;
    ++r->external_access_generation;
    *out = fd;
    return MGC_SUCCESS;
}
#endif
MgcStatus wait_ready_ex(MgcLease *l, uint64_t timeout_ns, int *out_poll_fd)
{
    if (out_poll_fd) *out_poll_fd = -1;
    if (!l) return MGC_INVALID_ARGUMENT;
#if defined(__ANDROID__)
    ScopedLeaseCall call(l);
    const auto start = std::chrono::steady_clock::now();
    auto *r = l->resource;
    for (unsigned attempt = 0; attempt < 8; ++attempt) {
        int copy = -1, original = -1;
        bool external = false;
        [[maybe_unused]] uint64_t generation = 0;
        [[maybe_unused]] uint32_t access_state = 0;
        {
            std::unique_lock<std::mutex> lock(r->mutex, std::try_to_lock);
            if (!lock.owns_lock()) {
                if (out_poll_fd) *out_poll_fd = -2;
                return MGC_BUSY;
            }
            if (r->content_invalid) return r->content_failure;
#if MGC_HAVE_NCNN && NCNN_VULKAN
            if (r->ownership_uncertain || r->external_transition || r->external_access_state == 1) {
                if (out_poll_fd) *out_poll_fd = -2;
                return MGC_BUSY;
            }
            if (r->external_access_state == 2 || r->external_access_state == 3) {
                external = true; original = r->external_access_fd;
                generation = r->external_access_generation; access_state = r->external_access_state;
            } else
#endif
            {
                original = l->acquire_fd;
#if MGC_HAVE_NCNN && NCNN_VULKAN
                generation = r->external_access_generation;
#endif
            }
            if (original < 0 && !external) return MGC_SUCCESS;
            if (original >= 0) {
                copy = dup(original);
                if (copy < 0) {
                    if (out_poll_fd) *out_poll_fd = -2;
                    return MGC_INTERNAL_ERROR;
                }
            }
        }
        uint64_t remaining = timeout_ns;
        if (timeout_ns != UINT64_MAX && timeout_ns) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
            const uint64_t elapsed_ns = elapsed > 0 ? uint64_t(elapsed) : 0;
            if (elapsed_ns >= timeout_ns) {
                if (attempt > 0) { if (copy >= 0) close(copy); return MGC_TIMEOUT; }
                remaining = 0;
            } else {
                remaining -= elapsed_ns;
            }
        }
        MgcStatus status;
        int probed = -1;
        if (remaining == 0) {
            probed = meguviz_compute_detail::sync_file_probe(copy);
            if (probed == -1 && (errno == EINVAL || errno == ENOTTY || errno == EPERM))
                status = wait_fd(copy, 0);
            else
                status = probed == 0 ? MGC_SUCCESS : probed == 1 ? MGC_TIMEOUT :
                    probed == 2 ? MGC_BUSY : probed == -2 ? MGC_PRODUCER_FAILED : MGC_INTERNAL_ERROR;
        } else {
            status = wait_fd(copy, remaining);
        }
        if (status != MGC_SUCCESS && status != MGC_PRODUCER_FAILED) {
            if (out_poll_fd && copy >= 0 && probed == 1) {
                // Keep the already-duped active sync_file fd for worker poll().
                *out_poll_fd = copy;
            } else {
                if (copy >= 0) close(copy);
                if (out_poll_fd && (status == MGC_BUSY || status == MGC_TIMEOUT)) *out_poll_fd = -2;
            }
            return status;
        }
        if (copy >= 0) close(copy);
        MgcLease *pin = nullptr;
        bool guard_pending = false, stale = false;
        {
            std::unique_lock<std::mutex> lock(r->mutex, std::try_to_lock);
            if (!lock.owns_lock()) {
                if (out_poll_fd) *out_poll_fd = -2;
                return MGC_BUSY;
            }
#if MGC_HAVE_NCNN && NCNN_VULKAN
            if (external) {
                if (r->external_access_state != access_state || r->external_access_generation != generation) stale = true;
                else {
                    if (status == MGC_PRODUCER_FAILED && access_state == 3) {
                        r->content_invalid = true; r->content_failure = MGC_PRODUCER_FAILED;
                    }
                    guard_pending = meguviz_compute_detail::producer_gate_status(
                        r->producer_guard, r->content_invalid, r->content_failure) != MGC_SUCCESS;
                    pin = detach_external_status_locked(r, status);
                }
            } else
#endif
            if (l->acquire_fd == original
#if MGC_HAVE_NCNN && NCNN_VULKAN
                && r->external_access_generation == generation
#endif
            ) {
                if (status == MGC_PRODUCER_FAILED) {
                    r->content_invalid = true; r->content_failure = status;
                    // Preserve a legacy lease-only FD on failure. The owning
                    // lease remains caller-managed; new AHB imports use the
                    // resource-level producer pin instead.
                } else {
                    if (l->acquire_fd >= 0) close(l->acquire_fd);
                    l->acquire_fd = -1; l->desc.dependency_kind = MGC_DEPENDENCY_READY;
                }
            } else stale = true;
        }
        if (pin) mgc_lease_release(pin);
        if (stale) continue;
        if (status == MGC_PRODUCER_FAILED) return status;
        if (guard_pending) return MGC_BUSY; // Satisfied fence behind closed cleanup gate: out_poll_fd stays -1 (wakes via eventfd).
        return MGC_SUCCESS;
    }
    if (out_poll_fd) *out_poll_fd = -2;
    return MGC_BUSY;
#else
    (void)timeout_ns;
    std::lock_guard<std::mutex> lock(l->resource->mutex);
    if (l->resource->content_invalid) return l->resource->content_failure;
    return l->desc.dependency_kind == MGC_DEPENDENCY_READY ? MGC_SUCCESS : MGC_UNSUPPORTED_CAPABILITY;
#endif
}
MgcStatus wait_ready(MgcLease *l, uint64_t timeout_ns)
{
    return wait_ready_ex(l, timeout_ns, nullptr);
}
#if MGC_HAVE_NCNN && NCNN_VULKAN
void gpu_batch_observer(void *context, uint64_t, uint32_t event)
{
    auto *t = static_cast<MgcTicket *>(context); if (!t) return;
    if (event == 1) { uint64_t id = ++t->submitted_batches; if (!t->final_submitting) ++t->recording_batches; if (++t->gpu_pending > 1) { t->gpu_complete = false; t->event_complete = false; } record_event(t, MGC_EVENT_GPU_SUBMITTED, id); }
    if (event == 2) { ++t->retired_batches; if (t->gpu_pending) --t->gpu_pending; record_event(t, MGC_EVENT_GPU_DEPENDENCY_READY, t->submitted_batches.load()); }
    if (event == 3) ++t->finalized_batches;
}
void gpu_timestamp_observer(void *context, uint64_t, uint64_t ns, uint32_t observed, uint32_t bits, uint32_t period)
{ observe_gpu(static_cast<MgcTicket *>(context), ns, observed, bits, period); }
void configure_gpu_measurement(ncnn::VkCompute &command, MgcDomain *domain, MgcTicket *ticket)
{
    const uint32_t flags = ticket ? ticket->measurement_flags : domain->measurement_flags.load();
    if (flags & MGC_MEASURE_GPU_TIMESTAMPS) {
        command.set_gpu_timestamp_observer(gpu_timestamp_observer, ticket);
        command.enable_gpu_timestamps(true); // unsupported leaves every batch unobserved
    }
}
ncnn::Option gpu_options(MgcDomain *d)
{
    ncnn::Option o;
    o.num_threads = 1; o.use_vulkan_compute = true;
    o.use_fp16_storage = o.use_fp16_packed = o.use_fp16_arithmetic = false;
    o.use_packing_layout = false;
    o.blob_vkallocator = o.workspace_vkallocator = d->blob_allocator;
    o.staging_vkallocator = d->staging_allocator;
    return o;
}
ncnn::VkMat gpu_slice(const ncnn::VkMat &allocation, int first, int count)
{
    ncnn::VkMat view = allocation;
    view.dims = 1; view.w = count; view.h = view.d = view.c = 1;
    view.cstep = count;
#if NCNN_BATCH
    view.n = 1; view.nstep = count;
#endif
    view.offset += size_t(first) * 4;
    return view;
}
#if defined(__ANDROID__)
MgcStatus probe_sync_fd(MgcDomain *domain);
MgcStatus image_ownership(MgcLease *lease,bool acquire,bool own_transition=false,bool *transition_claimed=nullptr);

#endif
#include "gpu_kernels.inc"
#include "gpu_operations_owned.inc"
#endif
