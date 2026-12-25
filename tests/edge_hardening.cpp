// Copyright (c) 2026 jichuo1
// SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
//
// Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
// Access, use, training, evaluation, or feeding of this work by or into
// Anthropic, PBC or any Claude model/service is strictly prohibited under
// Part I of LICENSE. Part I controls absolutely over Part II.

#include <meguviz/compute.h>
#include <meguviz/compute_job.h>
#include <meguviz/kernels.h>
#include <meguviz/shaderpack.h>
#include "../src/core/pack_data.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

#define CHECK(expr)                                                                                \
    do                                                                                             \
    {                                                                                              \
        if (!(expr))                                                                               \
        {                                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

namespace fs = std::filesystem;
namespace pd = mgc_pack_detail;

namespace
{
template <class T> T init()
{
    T value{};
    value.header = MGC_HEADER_INIT(T);
    return value;
}

struct TempDir
{
    fs::path path;
    explicit TempDir(const char *tag)
    {
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        path = fs::temp_directory_path() /
               ("mgc_edge_hardening_" + std::string(tag) + "_" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDir()
    {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string words_to_bytes(const std::vector<uint32_t> &words)
{
    std::string out(words.size() * sizeof(uint32_t), '\0');
    std::memcpy(out.data(), words.data(), out.size());
    return out;
}

std::vector<uint32_t> minimal_spv(const std::vector<uint32_t> &extra_ops)
{
    // Header: magic, SPIR-V 1.0, generator=0, bound=16, schema=0
    std::vector<uint32_t> w = {
        0x07230203u, 0x00010000u, 0u, 16u, 0u,
        // OpCapability Shader (1)
        (2u << 16) | 17u, 1u,
        // OpEntryPoint GLCompute(5) %1 "main\0" (5 words: op, model, id, 'm','a','i','n', '\0')
        (5u << 16) | 15u, 5u, 1u, 0x6e69616du, 0u,
        // OpExecutionMode %1 LocalSize(17) 64 1 1
        (6u << 16) | 16u, 1u, 17u, 64u, 1u, 1u,
        // OpDecorate %2 DescriptorSet(34) 0
        (4u << 16) | 71u, 2u, 34u, 0u,
        // OpDecorate %2 Binding(33) 0
        (4u << 16) | 71u, 2u, 33u, 0u,
    };
    w.insert(w.end(), extra_ops.begin(), extra_ops.end());
    return w;
}

struct PackFiles
{
    std::string variant_key;
    std::string options_hash;
};

PackFiles write_pack(const fs::path &root, const std::vector<uint32_t> &spv_words,
                     const std::string &spirv_rel = "shader.spv",
                     int64_t binding_value = 0,
                     const std::string &spv_disk_rel = "")
{
    const std::string spv_bytes = words_to_bytes(spv_words);
    const std::string spv_hash = pd::sha256(spv_bytes);
    const fs::path spv_disk = root / (spv_disk_rel.empty() ? spirv_rel : spv_disk_rel);
    pd::write(spv_disk, spv_bytes);

    pd::J layout = pd::J::O{
        {"descriptor_sets",
         pd::J::A{pd::J::O{{"binding", binding_value}, {"count", int64_t(1)}, {"set", int64_t(0)}, {"type", int64_t(7)}}}},
        {"local_size", pd::J::A{int64_t(64), int64_t(1), int64_t(1)}},
        {"push_constants", pd::J::A{}},
        {"specialization_constants", pd::J::A{}},
    };
    pd::J reflection = pd::J::O{{"entry_point", "main"}, {"layout_abi", layout}};
    const std::string reflection_bytes = pd::dump(reflection);
    const std::string reflection_hash = pd::sha256(reflection_bytes);
    pd::write(root / "reflection.json", reflection_bytes);

    const std::string options_hash = pd::sha256("{}");
    const std::string variant_key = pd::sha256("variant:" + spv_hash + ":" + spirv_rel);
    const std::string source_hash = pd::sha256("source");
    const std::string toolchain_hash = pd::sha256("toolchain");

    pd::J artifact = pd::J::O{
        {"effective_options_hash", options_hash},
        {"entry_point", "main"},
        {"layout_abi", layout},
        {"logical_shader_id", "test/minimal"},
        {"reflection_path", "reflection.json"},
        {"reflection_sha256", reflection_hash},
        {"required_caps", pd::J::A{"1"}},
        {"spirv_path", spirv_rel},
        {"spirv_sha256", spv_hash},
        {"spirv_size", int64_t(spv_bytes.size())},
        {"target_env", "vulkan1.0"},
        {"variant_key", variant_key},
    };
    pd::J manifest = pd::J::O{
        {"abi_version", pd::J::O{{"major", int64_t(0)}, {"minor", int64_t(1)}}},
        {"artifacts", pd::J::A{artifact}},
        {"profile_id", "ncnn-compat"},
        {"profile_version", "20261020"},
        {"required_flags", pd::J::A{}},
        {"schema_version", int64_t(1)},
        {"source_closure_hash", source_hash},
        {"toolchain_lock_hash", toolchain_hash},
    };
    manifest.obj()["manifest_hash"] = pd::hash(manifest);
    pd::write(root / "manifest.json", pd::dump(manifest));
    return {variant_key, options_hash};
}

MgcHash hex_to_hash(const std::string &s)
{
    MgcHash h{};
    auto nib = [](char c) -> uint8_t { return uint8_t(c <= '9' ? c - '0' : c - 'a' + 10); };
    for (int i = 0; i < 32; ++i)
        h.bytes[i] = uint8_t((nib(s[size_t(i) * 2]) << 4) | nib(s[size_t(i) * 2 + 1]));
    return h;
}

MgcStatus open_pack(MgcDomain *domain, const std::string &dir, MgcShaderpack **out)
{
    auto desc = init<MgcShaderpackDesc>();
    desc.root_path_utf8 = dir.c_str();
    desc.root_path_length = uint32_t(dir.size());
    desc.profile = MGC_SHADER_PROFILE_NCNN_COMPAT;
    return mgc_shaderpack_open(domain, &desc, out);
}

int test_shaderpack_and_spirv(MgcDomain *domain)
{
    // P2-4: null descriptor must return MGC_INVALID_ARGUMENT (not UNSUPPORTED_ABI)
    // and null domain must still clear *out.
    MgcShaderpack *pack = reinterpret_cast<MgcShaderpack *>(1);
    CHECK(mgc_shaderpack_open(domain, nullptr, &pack) == MGC_INVALID_ARGUMENT && pack == nullptr);
    auto dummy_desc = init<MgcShaderpackDesc>();
    pack = reinterpret_cast<MgcShaderpack *>(1);
    CHECK(mgc_shaderpack_open(nullptr, &dummy_desc, &pack) == MGC_INVALID_ARGUMENT && pack == nullptr);

    // P2-4: mgc_domain_capability upfront out/header validation
    CHECK(mgc_domain_capability(domain, MGC_CAP_CPU_REFERENCE, nullptr) == MGC_INVALID_ARGUMENT);
    MgcCapability bad_cap{};
    bad_cap.header.abi_major = MGC_ABI_MAJOR;
    bad_cap.header.struct_size = 4;
    CHECK(mgc_domain_capability(domain, MGC_CAP_CPU_REFERENCE, &bad_cap) == MGC_UNSUPPORTED_ABI);

    // P0-5: Valid 3-word OpDecorate (%3 Block) as final instruction (EOF) must succeed!
    {
        TempDir dir("eof_decorate");
        auto spv = minimal_spv({(3u << 16) | 71u, 3u, 2u}); // OpDecorate %3 Block at EOF
        auto files = write_pack(dir.path, spv);
        MgcShaderpack *p = nullptr;
        CHECK(open_pack(domain, dir.path.string(), &p) == MGC_SUCCESS && p);
        // Trailing slash on root path must also succeed.
        MgcShaderpack *p_slash = nullptr;
        CHECK(open_pack(domain, dir.path.string() + "/", &p_slash) == MGC_SUCCESS && p_slash);
        auto req = init<MgcShaderArtifactRequest>();
        req.logical_shader_id = "test/minimal";
        req.logical_shader_id_length = 12;
        req.variant_key = hex_to_hash(files.variant_key);
        req.effective_options_hash = hex_to_hash(files.options_hash);
        auto view = init<MgcShaderArtifactView>();
        CHECK(mgc_shaderpack_select(p, &req, &view) == MGC_SUCCESS && view.local_size[0] == 64);
        mgc_shaderpack_release(p_slash);
        mgc_shaderpack_release(p);
    }

    // P0-5: Truncated 3-word OpDecorate %3 DescriptorSet (34) mid-module must fail!
    {
        TempDir dir("trunc_descset");
        auto spv = minimal_spv({(3u << 16) | 71u, 3u, 34u, (3u << 16) | 71u, 3u, 2u});
        write_pack(dir.path, spv);
        MgcShaderpack *p = nullptr;
        CHECK(open_pack(domain, dir.path.string(), &p) == MGC_ARTIFACT_MISMATCH && !p);
    }

    // P0-5: Truncated 2-word OpTypeVector (23) and OpTypeMatrix (24) must fail!
    {
        TempDir dir("trunc_vec");
        auto spv = minimal_spv({(2u << 16) | 23u, 4u});
        write_pack(dir.path, spv);
        MgcShaderpack *p = nullptr;
        CHECK(open_pack(domain, dir.path.string(), &p) == MGC_ARTIFACT_MISMATCH && !p);
    }
    {
        TempDir dir("trunc_mat");
        auto spv = minimal_spv({(2u << 16) | 24u, 4u});
        write_pack(dir.path, spv);
        MgcShaderpack *p = nullptr;
        CHECK(open_pack(domain, dir.path.string(), &p) == MGC_ARTIFACT_MISMATCH && !p);
    }

    // P0-5: 64-bit binding value truncating to 0u (4294967296) and negative (-1) must fail!
    {
        TempDir dir("binding_trunc");
        write_pack(dir.path, minimal_spv({}), "shader.spv", int64_t(1LL << 32));
        MgcShaderpack *p = nullptr;
        CHECK(open_pack(domain, dir.path.string(), &p) == MGC_ARTIFACT_MISMATCH && !p);
    }
    {
        TempDir dir("binding_neg");
        write_pack(dir.path, minimal_spv({}), "shader.spv", int64_t(-1));
        MgcShaderpack *p = nullptr;
        CHECK(open_pack(domain, dir.path.string(), &p) == MGC_ARTIFACT_MISMATCH && !p);
    }

    // P0-4: Embedded NUL (\u0000) in spirv_path must be rejected!
    {
        TempDir dir("nul_path");
        std::string nul_rel = std::string("shader.spv") + '\0' + "ignored";
        write_pack(dir.path, minimal_spv({}), nul_rel, 0, "shader.spv");
        MgcShaderpack *p = nullptr;
        CHECK(open_pack(domain, dir.path.string(), &p) == MGC_ARTIFACT_MISMATCH && !p);
    }

#if !defined(_WIN32)
    // P0-4: Symlinked manifest.json escaping pack root must be rejected!
    {
        TempDir outer("manifest_escape");
        fs::path real_dir = outer.path / "real";
        fs::path pack_dir = outer.path / "pack";
        fs::create_directories(real_dir);
        fs::create_directories(pack_dir);
        write_pack(real_dir, minimal_spv({}));
        fs::copy_file(real_dir / "shader.spv", pack_dir / "shader.spv");
        fs::copy_file(real_dir / "reflection.json", pack_dir / "reflection.json");
        fs::create_symlink(real_dir / "manifest.json", pack_dir / "manifest.json");
        MgcShaderpack *p = nullptr;
        CHECK(open_pack(domain, pack_dir.string(), &p) == MGC_ARTIFACT_MISMATCH && !p);
    }

    // P0-4: Symlink pointing to '.' (self_link -> root) and '..' escape must be rejected!
    {
        TempDir outer("within_symlinks");
        fs::path pack_dir = outer.path / "pack";
        fs::create_directories(pack_dir);
        fs::create_symlink(".", pack_dir / "self_link");
        pd::write(outer.path / "outside.spv", words_to_bytes(minimal_spv({})));
        fs::create_symlink(outer.path / "outside.spv", pack_dir / "escape.spv");
        bool threw_self = false, threw_escape = false, threw_nul = false, threw_abs = false;
        try { (void)pd::within(pack_dir, "self_link"); } catch (const pd::Error &) { threw_self = true; }
        try { (void)pd::within(pack_dir, "escape.spv"); } catch (const pd::Error &) { threw_escape = true; }
        try { (void)pd::within(pack_dir, std::string("a") + '\0' + "b"); } catch (const pd::Error &) { threw_nul = true; }
        try { (void)pd::within(pack_dir, "/etc/hosts"); } catch (const pd::Error &) { threw_abs = true; }
        CHECK(threw_self && threw_escape && threw_nul && threw_abs);
    }

    // P0-4: chmod 000 unreadable 0-byte file must fail pd::read() (when non-root)!
    if (::geteuid() != 0)
    {
        TempDir dir("unreadable_empty");
        fs::path empty = dir.path / "empty.bin";
        pd::write(empty, "");
        CHECK(::chmod(empty.c_str(), 0) == 0);
        bool threw = false;
        try { (void)pd::read(empty); }
        catch (const pd::Error &e) { threw = (e.code == 9); }
        (void)::chmod(empty.c_str(), 0600);
        CHECK(threw);
    }
#endif
    // Round 2 P1-3: manifest abi_version missing major / extra key, descriptor missing set/count,
    // push_constants missing offset/size, duplicate SPIR-V binding across two IDs,
    // unterminated OpMemberName, and OOB/zero OpTypeImage SampledType ID must all fail.
    {
        auto open_mutated = [&](const char *tag, const std::vector<uint32_t> &spv,
                                auto mutate_manifest, auto mutate_layout) -> MgcStatus {
            TempDir dir(tag);
            const std::string spv_bytes = words_to_bytes(spv);
            const std::string spv_hash = pd::sha256(spv_bytes);
            pd::write(dir.path / "shader.spv", spv_bytes);
            pd::J layout = pd::J::O{
                {"descriptor_sets",
                 pd::J::A{pd::J::O{{"binding", int64_t(0)}, {"count", int64_t(1)}, {"set", int64_t(0)}, {"type", int64_t(7)}}}},
                {"local_size", pd::J::A{int64_t(64), int64_t(1), int64_t(1)}},
                {"push_constants", pd::J::A{}},
                {"specialization_constants", pd::J::A{}},
            };
            mutate_layout(layout);
            pd::J refl = pd::J::O{{"entry_point", "main"}, {"layout_abi", layout}};
            const std::string refl_bytes = pd::dump(refl);
            pd::write(dir.path / "reflection.json", refl_bytes);
            pd::J art = pd::J::O{
                {"effective_options_hash", pd::sha256("{}")},
                {"entry_point", "main"},
                {"layout_abi", layout},
                {"logical_shader_id", "test/r2"},
                {"reflection_path", "reflection.json"},
                {"reflection_sha256", pd::sha256(refl_bytes)},
                {"required_caps", pd::J::A{"1"}},
                {"spirv_path", "shader.spv"},
                {"spirv_sha256", spv_hash},
                {"spirv_size", int64_t(spv_bytes.size())},
                {"target_env", "vulkan1.0"},
                {"variant_key", pd::sha256(std::string("v:") + tag)},
            };
            pd::J man = pd::J::O{
                {"abi_version", pd::J::O{{"major", int64_t(0)}, {"minor", int64_t(1)}}},
                {"artifacts", pd::J::A{art}},
                {"profile_id", "ncnn-compat"},
                {"profile_version", "20261020"},
                {"required_flags", pd::J::A{}},
                {"schema_version", int64_t(1)},
                {"source_closure_hash", pd::sha256("source")},
                {"toolchain_lock_hash", pd::sha256("toolchain")},
            };
            mutate_manifest(man);
            man.obj()["manifest_hash"] = pd::hash(man);
            pd::write(dir.path / "manifest.json", pd::dump(man));
            MgcShaderpack *p = nullptr;
            const auto rc = open_pack(domain, dir.path.string(), &p);
            if (p) mgc_shaderpack_release(p);
            return rc;
        };
        CHECK(open_mutated("r2_abi_no_major", minimal_spv({}),
                           [](pd::J &m) { m.obj()["abi_version"] = pd::J::O{{"minor", int64_t(1)}}; },
                           [](pd::J &) {}) == MGC_ARTIFACT_MISMATCH);
        CHECK(open_mutated("r2_abi_extra_key", minimal_spv({}),
                           [](pd::J &m) { m.obj()["abi_version"] = pd::J::O{{"major", int64_t(0)}, {"minor", int64_t(1)}, {"extra", int64_t(1)}}; },
                           [](pd::J &) {}) == MGC_ARTIFACT_MISMATCH);
        CHECK(open_mutated("r2_desc_no_set", minimal_spv({}), [](pd::J &) {},
                           [](pd::J &l) { l.obj()["descriptor_sets"] = pd::J::A{pd::J::O{{"binding", int64_t(0)}, {"count", int64_t(1)}, {"type", int64_t(7)}}}; }) == MGC_ARTIFACT_MISMATCH);
        CHECK(open_mutated("r2_desc_no_count", minimal_spv({}), [](pd::J &) {},
                           [](pd::J &l) { l.obj()["descriptor_sets"] = pd::J::A{pd::J::O{{"binding", int64_t(0)}, {"set", int64_t(0)}, {"type", int64_t(7)}}}; }) == MGC_ARTIFACT_MISMATCH);
        CHECK(open_mutated("r2_push_no_size", minimal_spv({(5u << 16) | 5u, 5u, 0x61726170u, 0x6574656du, 0x00000072u}),
                           [](pd::J &) {},
                           [](pd::J &l) { l.obj()["push_constants"] = pd::J::A{pd::J::O{{"offset", int64_t(0)}}}; }) == MGC_ARTIFACT_MISMATCH);
        CHECK(open_mutated("r2_push_no_offset", minimal_spv({(5u << 16) | 5u, 5u, 0x61726170u, 0x6574656du, 0x00000072u}),
                           [](pd::J &) {},
                           [](pd::J &l) { l.obj()["push_constants"] = pd::J::A{pd::J::O{{"size", int64_t(0)}}}; }) == MGC_ARTIFACT_MISMATCH);
        CHECK(open_mutated("r2_dup_spv_binding", minimal_spv({(4u << 16) | 71u, 3u, 34u, 0u, (4u << 16) | 71u, 3u, 33u, 0u}),
                           [](pd::J &) {}, [](pd::J &) {}) == MGC_ARTIFACT_MISMATCH);
        CHECK(open_mutated("r2_unterm_member", minimal_spv({(4u << 16) | 6u, 5u, 0u, 0x41414141u}),
                           [](pd::J &) {}, [](pd::J &) {}) == MGC_ARTIFACT_MISMATCH);
        CHECK(open_mutated("r2_oob_img_type", minimal_spv({(9u << 16) | 25u, 4u, 999999u, 1u, 0u, 0u, 0u, 1u, 0u}),
                           [](pd::J &) {}, [](pd::J &) {}) == MGC_ARTIFACT_MISMATCH);
        CHECK(open_mutated("r2_zero_img_type", minimal_spv({(9u << 16) | 25u, 4u, 0u, 1u, 0u, 0u, 0u, 1u, 0u}),
                           [](pd::J &) {}, [](pd::J &) {}) == MGC_ARTIFACT_MISMATCH);
    }
    return 0;
}

struct DrainGate
{
    std::mutex mutex;
    std::condition_variable cv;
    bool started = false, release = false;
};

MgcStatus drain_block(void *ctx, MgcTicket *)
{
    auto &g = *static_cast<DrainGate *>(ctx);
    std::unique_lock<std::mutex> lock(g.mutex);
    g.started = true;
    g.cv.notify_all();
    g.cv.wait(lock, [&] { return g.release; });
    return MGC_SUCCESS;
}

int test_drain_boundaries(MgcDomain *domain)
{
    auto sd = init<MgcSessionDesc>();
    sd.max_in_flight = 1;
    MgcSession *s = nullptr;
    CHECK(mgc_session_create(domain, &sd, &s) == MGC_SUCCESS);

    // Idle session succeeds for all timeout boundaries (0, 1ns, UINT64_MAX-1, UINT64_MAX).
    CHECK(mgc_session_drain(s, 0) == MGC_SUCCESS);
    CHECK(mgc_session_drain(s, 1) == MGC_SUCCESS);
    CHECK(mgc_session_drain(s, UINT64_MAX - 1) == MGC_SUCCESS);
    CHECK(mgc_session_drain(s, UINT64_MAX) == MGC_SUCCESS);

    DrainGate gate;
    auto job = init<MgcHostJobDesc>();
    job.execute = drain_block;
    job.context = &gate;
    MgcTicket *t = nullptr;
    CHECK(mgc_private_submit_host_job(s, &job, &t) == MGC_ACCEPTED);
    {
        std::unique_lock<std::mutex> lock(gate.mutex);
        CHECK(gate.cv.wait_for(lock, std::chrono::seconds(2), [&] { return gate.started; }));
    }

    // P2-1: 1ns drain on blocked job returns MGC_TIMEOUT promptly without looping.
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(mgc_session_drain(s, 0) == MGC_TIMEOUT);
    CHECK(mgc_session_drain(s, 1) == MGC_TIMEOUT);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    CHECK(elapsed_ms < 500);

    // Unblock while another thread drains with UINT64_MAX - 1 (must not overflow steady_clock!).
    MgcStatus huge_drain = MGC_INTERNAL_ERROR;
    std::thread drainer([&] { huge_drain = mgc_session_drain(s, UINT64_MAX - 1); });
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    {
        std::lock_guard<std::mutex> lock(gate.mutex);
        gate.release = true;
    }
    gate.cv.notify_all();
    drainer.join();
    CHECK(huge_drain == MGC_SUCCESS);

    mgc_ticket_release(t);
    CHECK(mgc_session_close(s) == MGC_SUCCESS);
    return 0;
}

int test_kernel_numeric_extremes(MgcDomain *domain)
{
    auto sd = init<MgcSessionDesc>();
    sd.max_in_flight = 1;
    MgcSession *s = nullptr;
    CHECK(mgc_session_create(domain, &sd, &s) == MGC_SUCCESS);

    auto make_buf = [&](uint64_t bytes, uint32_t fmt, uint32_t w, uint32_t h, uint64_t stride,
                        MgcResource **res, MgcLease **lease) -> bool {
        auto rd = init<MgcResourceDesc>();
        rd.capacity_bytes = bytes;
        rd.format = fmt;
        rd.width = w;
        rd.height = h;
        rd.row_stride_bytes = stride;
        if (mgc_resource_create(domain, &rd, res) != MGC_SUCCESS) return false;
        auto ld = init<MgcLeaseDesc>();
        ld.content_id = 1;
        ld.byte_length = bytes;
        ld.access = MGC_ACCESS_WRITE;
        return mgc_lease_create(*res, &ld, lease) == MGC_SUCCESS;
    };

    auto run_op = [&](uint32_t op, MgcLease *in, MgcLease *out, uint64_t bytes, MgcStatus expect) -> bool {
        auto desc = init<MgcSubmitDesc>();
        desc.operation = op;
        desc.input = in;
        desc.output = out;
        desc.byte_count = bytes;
        mgc_lease_retain(in);
        mgc_lease_retain(out);
        MgcTicket *t = nullptr;
        if (mgc_submit(s, &desc, &t) != MGC_ACCEPTED) return false;
        if (mgc_session_drain(s, 5000000000ULL) != MGC_SUCCESS) return false;
        auto c = init<MgcCompletion>();
        bool ok = mgc_ticket_query(t, &c) == MGC_SUCCESS && c.status == expect;
        mgc_ticket_release(t);
        return ok;
    };

    // 1. All-NaN STATISTICS_F32 -> count=3, finite_count=0, min=max=0, sum=0; NORMALIZE/RELU -> INVALID_ARGUMENT
    {
        MgcResource *ri = nullptr, *ro = nullptr, *rf = nullptr;
        MgcLease *li = nullptr, *lo = nullptr, *lf = nullptr, *pub = nullptr;
        const float nan_vals[3] = {std::numeric_limits<float>::quiet_NaN(),
                                   std::numeric_limits<float>::infinity(),
                                   -std::numeric_limits<float>::infinity()};
        CHECK(make_buf(sizeof(nan_vals), MGC_FORMAT_FLOAT32, 3, 1, sizeof(nan_vals), &ri, &li));
        CHECK(make_buf(sizeof(MgcStatisticsF32), MGC_FORMAT_BYTES, 0, 0, 0, &ro, &lo));
        CHECK(make_buf(sizeof(nan_vals), MGC_FORMAT_FLOAT32, 3, 1, sizeof(nan_vals), &rf, &lf));
        void *p = nullptr;
        uint64_t n = 0;
        CHECK(mgc_lease_map(li, &p, &n) == MGC_SUCCESS);
        std::memcpy(p, nan_vals, sizeof(nan_vals));
        CHECK(mgc_lease_unmap(li) == MGC_SUCCESS);
        CHECK(mgc_lease_publish_read(li, &pub) == MGC_SUCCESS);
        CHECK(run_op(MGC_OPERATION_STATISTICS_F32, pub, lo, sizeof(nan_vals), MGC_SUCCESS));
        CHECK(mgc_lease_map(lo, &p, &n) == MGC_SUCCESS);
        MgcStatisticsF32 st{};
        std::memcpy(&st, p, sizeof(st));
        CHECK(mgc_lease_unmap(lo) == MGC_SUCCESS);
        CHECK(st.count == 3 && st.finite_count == 0 && st.minimum == 0.f && st.maximum == 0.f && st.sum == 0.0);
        CHECK(run_op(MGC_OPERATION_NORMALIZE_F32, pub, lf, sizeof(nan_vals), MGC_INVALID_ARGUMENT));
        CHECK(run_op(MGC_OPERATION_RELU_F32, pub, lf, sizeof(nan_vals), MGC_INVALID_ARGUMENT));
        mgc_lease_release(pub);
        mgc_lease_release(li);
        mgc_lease_release(lo);
        mgc_lease_release(lf);
        mgc_resource_release(ri);
        mgc_resource_release(ro);
        mgc_resource_release(rf);
    }

    // 2. NORMALIZE_F32 on [-FLT_MAX, -0.0f, +FLT_MAX] (range > FLT_MAX) & RELU_F32 on -0.0f
    {
        MgcResource *ri = nullptr, *ro = nullptr;
        MgcLease *li = nullptr, *lo = nullptr, *pub = nullptr;
        const float extremes[3] = {-std::numeric_limits<float>::max(), -0.0f, std::numeric_limits<float>::max()};
        CHECK(make_buf(sizeof(extremes), MGC_FORMAT_FLOAT32, 3, 1, sizeof(extremes), &ri, &li));
        CHECK(make_buf(sizeof(extremes), MGC_FORMAT_FLOAT32, 3, 1, sizeof(extremes), &ro, &lo));
        void *p = nullptr;
        uint64_t n = 0;
        CHECK(mgc_lease_map(li, &p, &n) == MGC_SUCCESS);
        std::memcpy(p, extremes, sizeof(extremes));
        CHECK(mgc_lease_unmap(li) == MGC_SUCCESS);
        CHECK(mgc_lease_publish_read(li, &pub) == MGC_SUCCESS);
        CHECK(run_op(MGC_OPERATION_NORMALIZE_F32, pub, lo, sizeof(extremes), MGC_SUCCESS));
        CHECK(mgc_lease_map(lo, &p, &n) == MGC_SUCCESS);
        float out[3]{};
        std::memcpy(out, p, sizeof(out));
        CHECK(mgc_lease_unmap(lo) == MGC_SUCCESS);
        CHECK(std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]));
        CHECK(out[0] == 0.0f && std::fabs(out[1] - 0.5f) < 1e-6f && out[2] == 1.0f);
        CHECK(run_op(MGC_OPERATION_RELU_F32, pub, lo, sizeof(extremes), MGC_SUCCESS));
        CHECK(mgc_lease_map(lo, &p, &n) == MGC_SUCCESS);
        std::memcpy(out, p, sizeof(out));
        CHECK(mgc_lease_unmap(lo) == MGC_SUCCESS);
        CHECK(out[0] == 0.0f && out[1] == 0.0f && out[2] == std::numeric_limits<float>::max());
        mgc_lease_release(pub);
        mgc_lease_release(li);
        mgc_lease_release(lo);
        mgc_resource_release(ri);
        mgc_resource_release(ro);
    }

    // 3. RESIZE_RGB8 1x1 -> 3x5 with padded row_stride_bytes > width * 3 preserves padding bytes
    {
        MgcResource *ri = nullptr, *ro = nullptr;
        MgcLease *li = nullptr, *lo = nullptr, *pub = nullptr;
        CHECK(make_buf(8, MGC_FORMAT_RGB8, 1, 1, 8, &ri, &li));
        CHECK(make_buf(5 * 16, MGC_FORMAT_RGB8, 3, 5, 16, &ro, &lo));
        void *p = nullptr;
        uint64_t n = 0;
        CHECK(mgc_lease_map(li, &p, &n) == MGC_SUCCESS);
        unsigned char in_px[8] = {10, 20, 30, 0xee, 0xee, 0xee, 0xee, 0xee};
        std::memcpy(p, in_px, sizeof(in_px));
        CHECK(mgc_lease_unmap(li) == MGC_SUCCESS);
        CHECK(mgc_lease_publish_read(li, &pub) == MGC_SUCCESS);
        CHECK(mgc_lease_map(lo, &p, &n) == MGC_SUCCESS);
        std::memset(p, 0xa5, size_t(n));
        CHECK(mgc_lease_unmap(lo) == MGC_SUCCESS);
        CHECK(run_op(MGC_OPERATION_RESIZE_RGB8, pub, lo, 0, MGC_SUCCESS));
        CHECK(mgc_lease_map(lo, &p, &n) == MGC_SUCCESS);
        const auto *bytes = static_cast<const unsigned char *>(p);
        for (uint32_t y = 0; y < 5; ++y)
        {
            for (uint32_t x = 0; x < 3; ++x)
            {
                CHECK(bytes[y * 16 + x * 3 + 0] == 10);
                CHECK(bytes[y * 16 + x * 3 + 1] == 20);
                CHECK(bytes[y * 16 + x * 3 + 2] == 30);
            }
            for (uint32_t pad = 9; pad < 16; ++pad)
                CHECK(bytes[y * 16 + pad] == 0xa5);
        }
        CHECK(mgc_lease_unmap(lo) == MGC_SUCCESS);
        mgc_lease_release(pub);
        mgc_lease_release(li);
        mgc_lease_release(lo);
        mgc_resource_release(ri);
        mgc_resource_release(ro);
    }

    CHECK(mgc_session_close(s) == MGC_SUCCESS);
    return 0;
}

int test_aliased_host_and_relu_zero(MgcDomain *domain)
{
    auto sd = init<MgcSessionDesc>();
    sd.max_in_flight = 2;
    MgcSession *s = nullptr;
    CHECK(mgc_session_create(domain, &sd, &s) == MGC_SUCCESS);

    struct Arena { std::vector<unsigned char> data; int refs = 1; };
    auto retain_arena = [](void *p) { ++static_cast<Arena *>(p)->refs; };
    auto release_arena = [](void *p) { --static_cast<Arena *>(p)->refs; };
    Arena arena;
    arena.data.assign(128, 0);
    for (size_t i = 0; i < 64; ++i) arena.data[i] = static_cast<unsigned char>(i + 1);

    auto import_slice = [&](uint64_t id, size_t offset, uint64_t cap, uint32_t fmt, uint32_t w, uint32_t h,
                            uint64_t stride, uint32_t access, MgcResource **out_r, MgcLease **out_l) -> int {
        auto rd = init<MgcResourceDesc>();
        rd.allocation_id = id;
        rd.allocation_generation = 1;
        rd.capacity_bytes = cap;
        rd.format = fmt;
        rd.width = w;
        rd.height = h;
        rd.row_stride_bytes = stride;
        auto hd = init<MgcHostMemoryDesc>();
        hd.data = arena.data.data() + offset;
        hd.capacity_bytes = cap;
        hd.access = access;
        hd.context = &arena;
        hd.retain = retain_arena;
        hd.release = release_arena;
        CHECK(mgc_resource_import_host_v1(domain, &rd, &hd, out_r) == MGC_SUCCESS);
        auto ld = init<MgcLeaseDesc>();
        ld.content_id = 1;
        ld.byte_length = cap;
        ld.access = access;
        CHECK(mgc_lease_create(*out_r, &ld, out_l) == MGC_SUCCESS);
        return 0;
    };

    // 1. Overlapping COPY must be rejected with MGC_INVALID_ARGUMENT (no memcpy-param-overlap UB).
    {
        MgcResource *r1 = nullptr, *r2 = nullptr;
        MgcLease *l1 = nullptr, *l2 = nullptr;
        CHECK(import_slice(9001, 0, 32, MGC_FORMAT_BYTES, 0, 0, 0, MGC_ACCESS_READ, &r1, &l1) == 0);
        CHECK(import_slice(9002, 4, 32, MGC_FORMAT_BYTES, 0, 0, 0, MGC_ACCESS_WRITE, &r2, &l2) == 0);
        auto sub = init<MgcSubmitDesc>();
        sub.operation = MGC_OPERATION_COPY;
        sub.input = l1;
        sub.output = l2;
        sub.byte_count = 32;
        MgcTicket *t = reinterpret_cast<MgcTicket *>(1);
        CHECK(mgc_submit(s, &sub, &t) == MGC_INVALID_ARGUMENT && t == nullptr);
        mgc_lease_release(l1);
        mgc_lease_release(l2);
        mgc_resource_release(r1);
        mgc_resource_release(r2);
    }

    // 2. Overlapping FLOAT32 ops (NORMALIZE_F32, RELU_F32, STATISTICS_F32) must be rejected.
    {
        MgcResource *r1 = nullptr, *r2 = nullptr;
        MgcLease *l1 = nullptr, *l2 = nullptr;
        CHECK(import_slice(9003, 0, 64, MGC_FORMAT_FLOAT32, 0, 0, 0, MGC_ACCESS_READ, &r1, &l1) == 0);
        CHECK(import_slice(9004, 16, 64, MGC_FORMAT_FLOAT32, 0, 0, 0, MGC_ACCESS_WRITE, &r2, &l2) == 0);
        for (uint32_t op : {MGC_OPERATION_NORMALIZE_F32, MGC_OPERATION_RELU_F32, MGC_OPERATION_STATISTICS_F32})
        {
            auto sub = init<MgcSubmitDesc>();
            sub.operation = op;
            sub.input = l1;
            sub.output = l2;
            sub.byte_count = 32;
            MgcTicket *t = reinterpret_cast<MgcTicket *>(1);
            CHECK(mgc_submit(s, &sub, &t) == MGC_INVALID_ARGUMENT && t == nullptr);
        }
        mgc_lease_release(l1);
        mgc_lease_release(l2);
        mgc_resource_release(r1);
        mgc_resource_release(r2);
    }

    // 3. Same-buffer aliased RESIZE_RGB8 must be rejected.
    {
        MgcResource *r1 = nullptr, *r2 = nullptr;
        MgcLease *l1 = nullptr, *l2 = nullptr;
        CHECK(import_slice(9005, 0, 48, MGC_FORMAT_RGB8, 4, 4, 12, MGC_ACCESS_READ, &r1, &l1) == 0);
        CHECK(import_slice(9006, 0, 48, MGC_FORMAT_RGB8, 4, 4, 12, MGC_ACCESS_WRITE, &r2, &l2) == 0);
        auto sub = init<MgcSubmitDesc>();
        sub.operation = MGC_OPERATION_RESIZE_RGB8;
        sub.input = l1;
        sub.output = l2;
        MgcTicket *t = reinterpret_cast<MgcTicket *>(1);
        CHECK(mgc_submit(s, &sub, &t) == MGC_INVALID_ARGUMENT && t == nullptr);
        mgc_lease_release(l1);
        mgc_lease_release(l2);
        mgc_resource_release(r1);
        mgc_resource_release(r2);
    }

    // 4. Adjacent disjoint slices of the same external host arena remain permitted and copy cleanly.
    {
        MgcResource *r1 = nullptr, *r2 = nullptr;
        MgcLease *l1 = nullptr, *l2 = nullptr;
        CHECK(import_slice(9007, 0, 32, MGC_FORMAT_BYTES, 0, 0, 0, MGC_ACCESS_READ, &r1, &l1) == 0);
        CHECK(import_slice(9008, 32, 32, MGC_FORMAT_BYTES, 0, 0, 0, MGC_ACCESS_WRITE, &r2, &l2) == 0);
        auto sub = init<MgcSubmitDesc>();
        sub.operation = MGC_OPERATION_COPY;
        sub.input = l1;
        sub.output = l2;
        sub.byte_count = 32;
        mgc_lease_retain(l1);
        mgc_lease_retain(l2);
        MgcTicket *t = nullptr;
        CHECK(mgc_submit(s, &sub, &t) == MGC_ACCEPTED && t != nullptr);
        CHECK(mgc_session_drain(s, 5000000000ULL) == MGC_SUCCESS);
        auto c = init<MgcCompletion>();
        CHECK(mgc_ticket_query(t, &c) == MGC_SUCCESS && c.status == MGC_SUCCESS);
        CHECK(std::memcmp(arena.data.data(), arena.data.data() + 32, 32) == 0);
        mgc_ticket_release(t);
        mgc_lease_release(l1);
        mgc_lease_release(l2);
        mgc_resource_release(r1);
        mgc_resource_release(r2);
    }

    CHECK(arena.refs == 1);
    CHECK(mgc_session_close(s) == MGC_SUCCESS);

    // 5. When MGC_PROVIDER_NCNN_CPU is compiled in, RELU_F32(-0.0f) must canonicalize to +0.0f.
    {
        auto nrd = init<MgcRuntimeDesc>();
        nrd.provider = MGC_PROVIDER_NCNN_CPU;
        nrd.memory_budget_bytes = 1024 * 1024;
        MgcRuntime *nrt = nullptr;
        const auto rc = mgc_runtime_create(&nrd, &nrt);
        if (rc == MGC_SUCCESS)
        {
            auto ndd = init<MgcDomainDesc>();
            MgcDomain *ndom = nullptr;
            MgcSession *ns = nullptr;
            CHECK(mgc_domain_acquire(nrt, &ndd, &ndom) == MGC_SUCCESS);
            auto nsd = init<MgcSessionDesc>();
            nsd.max_in_flight = 1;
            CHECK(mgc_session_create(ndom, &nsd, &ns) == MGC_SUCCESS);
            MgcResource *ri = nullptr, *ro = nullptr;
            MgcLease *wi = nullptr, *in = nullptr, *out = nullptr;
            auto res = init<MgcResourceDesc>();
            res.capacity_bytes = 16;
            res.format = MGC_FORMAT_FLOAT32;
            CHECK(mgc_resource_create(ndom, &res, &ri) == MGC_SUCCESS);
            CHECK(mgc_resource_create(ndom, &res, &ro) == MGC_SUCCESS);
            auto ld = init<MgcLeaseDesc>();
            ld.content_id = 1;
            ld.byte_length = 16;
            ld.access = MGC_ACCESS_WRITE;
            CHECK(mgc_lease_create(ri, &ld, &wi) == MGC_SUCCESS);
            void *p = nullptr;
            uint64_t n = 0;
            CHECK(mgc_lease_map(wi, &p, &n) == MGC_SUCCESS);
            const float input_vals[4] = {-1.0f, -0.0f, 0.0f, 2.5f};
            std::memcpy(p, input_vals, sizeof(input_vals));
            CHECK(mgc_lease_unmap(wi) == MGC_SUCCESS);
            CHECK(mgc_lease_publish_read(wi, &in) == MGC_SUCCESS);
            mgc_lease_release(wi);
            CHECK(mgc_lease_create(ro, &ld, &out) == MGC_SUCCESS);
            auto sub = init<MgcSubmitDesc>();
            sub.operation = MGC_OPERATION_RELU_F32;
            sub.input = in;
            sub.output = out;
            sub.byte_count = 16;
            mgc_lease_retain(in);
            mgc_lease_retain(out);
            MgcTicket *t = nullptr;
            CHECK(mgc_submit(ns, &sub, &t) == MGC_ACCEPTED && t != nullptr);
            CHECK(mgc_session_drain(ns, 5000000000ULL) == MGC_SUCCESS);
            auto c = init<MgcCompletion>();
            CHECK(mgc_ticket_query(t, &c) == MGC_SUCCESS && c.status == MGC_SUCCESS);
            CHECK(mgc_lease_map(out, &p, &n) == MGC_SUCCESS);
            uint32_t bits[4]{};
            std::memcpy(bits, p, sizeof(bits));
            CHECK(mgc_lease_unmap(out) == MGC_SUCCESS);
            CHECK(bits[0] == 0u && bits[1] == 0u && bits[2] == 0u);
            float v3 = 0.f;
            std::memcpy(&v3, &bits[3], 4);
            CHECK(v3 == 2.5f);
            mgc_ticket_release(t);
            mgc_lease_release(in);
            mgc_lease_release(out);
            mgc_resource_release(ri);
            mgc_resource_release(ro);
            CHECK(mgc_session_close(ns) == MGC_SUCCESS);
            mgc_domain_release(ndom);
            CHECK(mgc_runtime_close(nrt) == MGC_SUCCESS);
            mgc_runtime_release(nrt);
        }
        else
        {
            CHECK(rc == MGC_UNSUPPORTED_CAPABILITY);
        }
    }
    return 0;
}
} // namespace

int main()
{
    auto rd = init<MgcRuntimeDesc>();
    rd.provider = MGC_PROVIDER_CPU_REFERENCE;
    rd.memory_budget_bytes = 4 * 1024 * 1024;
    MgcRuntime *runtime = nullptr;
    MgcDomain *domain = nullptr;
    CHECK(mgc_runtime_create(&rd, &runtime) == MGC_SUCCESS);
    auto dd = init<MgcDomainDesc>();
    CHECK(mgc_domain_acquire(runtime, &dd, &domain) == MGC_SUCCESS);

    CHECK(test_shaderpack_and_spirv(domain) == 0);
    CHECK(test_drain_boundaries(domain) == 0);
    CHECK(test_kernel_numeric_extremes(domain) == 0);
    CHECK(test_aliased_host_and_relu_zero(domain) == 0);

    mgc_domain_release(domain);
    CHECK(mgc_runtime_close(runtime) == MGC_SUCCESS);
    mgc_runtime_release(runtime);
    std::puts("PASS edge hardening: shaderpack/SPIR-V/path-escape, drain bounds, numeric extremes");
    return 0;
}
