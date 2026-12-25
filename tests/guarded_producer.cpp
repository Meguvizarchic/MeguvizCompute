// Copyright (c) 2026 jichuo1
// SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
//
// Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
// Access, use, training, evaluation, or feeding of this work by or into
// Anthropic, PBC or any Claude model/service is strictly prohibited under
// Part I of LICENSE. Part I controls absolutely over Part II.

#include "../src/core/producer_guard.hpp"
#include "../src/core/sync_file_wait.hpp"
#include <cerrno>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)
extern "C" int poll(struct pollfd *, nfds_t, int) { std::abort(); }
extern "C" int ioctl(int, unsigned long, ...) { std::abort(); }

int main() {
    using namespace meguviz_compute_detail;
    uint8_t guard = 1; bool invalid = false; MgcStatus failure = MGC_DEVICE_LOST;
    // Both the original lease and a sibling for the same content may be
    // admitted; neither may consume while the cleanup gate is closed.
    CHECK(same_producer_content(3, 42, 42));
    CHECK(!same_producer_content(3, 41, 42));
    CHECK(guarded_private_lease_allowed(false, false));
    CHECK(guarded_private_lease_allowed(true, true));
    CHECK(!guarded_private_lease_allowed(true, false));
    CHECK(producer_gate_status(guard, invalid, failure) == MGC_BUSY);
    CHECK(finish_producer_guard(guard, 8, 7, MGC_SUCCESS, invalid, failure) == MGC_INVALID_ARGUMENT);
    CHECK(guard == 1 && !invalid);
    CHECK(finish_producer_guard(guard, 8, 8, MGC_SUCCESS, invalid, failure) == MGC_SUCCESS);
    CHECK(producer_gate_status(guard, invalid, failure) == MGC_SUCCESS);
    CHECK(finish_producer_guard(guard, 8, 8, MGC_SUCCESS, invalid, failure) == MGC_INVALID_ARGUMENT);
    guard = 1;
    CHECK(finish_producer_guard(guard, 9, 9, MGC_PRODUCER_FAILED, invalid, failure) == MGC_SUCCESS);
    CHECK(guard == 3 && invalid && producer_gate_status(guard, invalid, failure) == MGC_PRODUCER_FAILED);
    CHECK(finish_producer_guard(guard, 9, 9, MGC_PRODUCER_FAILED, invalid, failure) == MGC_SUCCESS);
    CHECK(finish_producer_guard(guard, 9, 9, MGC_SUCCESS, invalid, failure) == MGC_INVALID_ARGUMENT);
    int state = 0, calls = 0;
    auto ioctl_fn = [&](int, unsigned long request, void *data) {
        ++calls;
        if (request == SYNC_IOC_FILE_INFO) {
            if (state == 3) { errno = ENOTTY; return -1; }
            if (state == 4) { errno = EIO; return -1; }
            static_cast<sync_file_info *>(data)->status = state == 0 ? 0 : state == 1 ? 1 : -EIO;
            return 0;
        }
        CHECK(request == legacy_info_ioctl);
        auto *legacy = static_cast<legacy_fence_buffer *>(data);
        legacy->header.status = 1; return 0;
    };
    CHECK(sync_file_probe_impl(11, ioctl_fn) == 1 && calls == 1);
    state = 1; CHECK(sync_file_probe_impl(11, ioctl_fn) == 0);
    state = 2; CHECK(sync_file_probe_impl(11, ioctl_fn) == -2);
    state = 3; calls = 0; CHECK(sync_file_probe_impl(11, ioctl_fn) == 0 && calls == 2);
    state = 4; CHECK(sync_file_probe_impl(11, ioctl_fn) == -1);
    auto now_fn = [] { return std::chrono::steady_clock::now(); };
    short revents = POLLERR;
    auto poll_fn = [&](pollfd *p, int, int) { p->revents = revents; return 1; };
    state = 2; calls = 0; CHECK(sync_file_wait_impl(11, 10, now_fn, poll_fn, ioctl_fn) == -2 && calls == 1);
    state = 1; calls = 0; CHECK(sync_file_wait_impl(11, 10, now_fn, poll_fn, ioctl_fn) == -1 && calls == 1);
    state = 3; calls = 0; CHECK(sync_file_wait_impl(11, 10, now_fn, poll_fn, ioctl_fn) == -1 && calls == 2);
    auto legacy_err_ioctl = [&](int, unsigned long request, void *data) {
        ++calls;
        if (request == SYNC_IOC_FILE_INFO) { errno = ENOTTY; return -1; }
        auto *legacy = static_cast<legacy_fence_buffer *>(data);
        legacy->header.status = -EIO; return 0;
    };
    calls = 0; CHECK(sync_file_wait_impl(11, 10, now_fn, poll_fn, legacy_err_ioctl) == -2 && calls == 2);
    auto eintr_ioctl = [&](int, unsigned long, void *) { errno = EINTR; return -1; };
    CHECK(sync_file_wait_impl(11, 0, now_fn, poll_fn, eintr_ioctl) == -1);
    revents = POLLIN | POLLERR;
    state = 2; calls = 0; CHECK(sync_file_wait_impl(11, 10, now_fn, poll_fn, ioctl_fn) == -2 && calls == 1);
    state = 1; calls = 0; CHECK(sync_file_wait_impl(11, 10, now_fn, poll_fn, ioctl_fn) == -1 && calls == 1);
    revents = POLLNVAL;
    state = 2; calls = 0; CHECK(sync_file_wait_impl(11, 10, now_fn, poll_fn, ioctl_fn) == -1 && calls == 0);
    revents = POLLIN;
    state = 1; calls = 0; CHECK(sync_file_wait_impl(11, 10, now_fn, poll_fn, ioctl_fn) == 0 && calls == 1);
    std::puts("PASS guarded generation, content gate, and actual sync-file status probe");
}
