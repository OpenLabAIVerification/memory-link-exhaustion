#include "cuda_shim.h"
#include "batched_shim.h"
#include "../../mcl/kernels.cu"
#include "../../mcl/kernels_batched.cu"
#include "batched_driver.h"

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

static unsigned long long arg(char** argv, int i) { return strtoull(argv[i], nullptr, 10); }

static std::atomic<int> H_mode{0}, H_ran{0}, H_used{0}, H_paused{0}, H_release{0}, H_released{0}, H_decided{0};
static std::atomic<int> H_retires{0}, H_publishes{0}, H_waits_failed{0};

static bool h_wait(std::atomic<int>& f, int ms) {
    auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (!f.load()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::yield();
    }
    return true;
}

static void h_delay(int who) {
    static thread_local unsigned long long s = 0;
    if (!s) s = 0x9E3779B97F4A7C15ULL ^ (unsigned long long)(who + 7) * 0xBF58476D1CE4E5B9ULL;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    auto end = std::chrono::steady_clock::now() + std::chrono::microseconds((long long)(s % 21));
    while (std::chrono::steady_clock::now() < end) {
    }
}

extern "C" void emu_handoff_hook(int where, int who) {
    int mode = H_mode.load();
    if (mode == 2) {
        h_delay(who);
        return;
    }
    if (mode != 1) return;
    switch (where) {
    case MCLB_HOOK_W_RAN:
        H_ran.fetch_add(1);
        break;
    case MCLB_HOOK_W_OBSERVED:
        if (H_ran.load() >= 1 && !H_used.exchange(1)) {
            H_paused.store(1);
            if (!h_wait(H_release, 5000)) H_waits_failed.fetch_add(1);
            H_released.store(1);
        }
        break;
    case MCLB_HOOK_W_DECIDED:
        if (H_released.load() && !H_decided.load()) H_decided.store(1);
        break;
    case MCLB_HOOK_C_BEFORE_RETIRE:
        if (H_retires.fetch_add(1) == 0 && !h_wait(H_paused, 5000)) H_waits_failed.fetch_add(1);
        break;
    case MCLB_HOOK_C_BEFORE_PUBLISH:
        if (H_publishes.fetch_add(1) == 1 && H_paused.load()) {
            H_release.store(1);
            if (!h_wait(H_decided, 5000)) H_waits_failed.fetch_add(1);
        }
        break;
    }
}

static std::atomic<int> P_started{0}, P_exited{0};

extern "C" void emu_pool_hook(int where, int who) {
    (void)who;
    if (where == MCLB_HOOK_W_START) P_started.fetch_add(1);
    if (where == MCLB_HOOK_W_EXIT) P_exited.fetch_add(1);
}

static std::atomic<unsigned long long> G_viol{0}, G_after_fail{0};
static std::atomic<int> G_hold_ms{0}, G_held{0};

extern "C" void emu_gather_hook(const void* dst, uint64_t bytes, int who) {
    if (emu_failed) G_after_fail.fetch_add(1);
    if (emu_pending_in((uint64_t)(uintptr_t)dst, bytes, 1)) {
        G_viol.fetch_add(1);
        emu_violation("%s %d gathers into staging [%p, +%llu) that a queued copy still reads",
                      who < 0 ? "the caller" : "worker", who, dst, (unsigned long long)bytes);
    }
    if (who == 0 && G_hold_ms.load() > 0 && !G_held.exchange(1))
        std::this_thread::sleep_for(std::chrono::milliseconds(G_hold_ms.load()));
}

static std::vector<u64> list(const char* s) {
    std::vector<u64> out;
    std::string t(s);
    size_t p = 0;
    while (p <= t.size()) {
        size_t q = t.find(',', p);
        if (q == std::string::npos) q = t.size();
        if (q > p) out.push_back(strtoull(t.substr(p, q - p).c_str(), nullptr, 10));
        p = q + 1;
    }
    return out;
}

static u64* alloc_words(u64 n) {
    void* p = nullptr;
    if (posix_memalign(&p, 256, (size_t)(n ? n * 8 : 8)) != 0) {
        fprintf(stderr, "alloc failed\n");
        exit(2);
    }
    memset(p, 0, (size_t)(n * 8));
    return (u64*)p;
}

static EmuKernel* CYCLE_KERNEL = emu_kernel("mclb_cycle");
static unsigned long long& LAUNCHES = emu_launches;
static unsigned long long& HTOD_CALLS = emu_htod_calls;

static void set_api() {
    mclb_api a;
    emu_fill_api(&a);
    mclb_set_api(&a);
}

static int die(const char* what) {
    fprintf(stderr, "%s: %s\n", what, mclb_error());
    return 3;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string what = argv[1];
    set_api();
    const u64 W = MCL_W, b = 8 * MCL_W;
    if (what == "cheat") {
        if (argc != 15 && argc != 16) { fprintf(stderr, "bad args\n"); return 2; }
        u64 M = arg(argv, 2), seed = arg(argv, 3);
        std::vector<u64> nonces = list(argv[4]);
        u64 chains = arg(argv, 5), rounds = arg(argv, 6), nu = arg(argv, 7), block = arg(argv, 8);
        u64 pkey = arg(argv, 9), thr = arg(argv, 10), direct_max = arg(argv, 11);
        int threads = (int)arg(argv, 12);
        u64 chunk_lines = arg(argv, 13);
        int poison = (int)arg(argv, 14);
        u64 dkey = mcl_mix(seed ^ 0x5851F42D4C957F2DULL);
        u64 nw = M * W;
        u64* hbm = alloc_words(nw);
        u64* host = alloc_words(nw);
        emu_launch(2, 64, [&] { mcl_fill(hbm, nw, dkey); });
        emu_launch(2, 64, [&] { mcl_fill(host, nw, dkey); });
        u64 placed[1] = {0};
        if (poison) emu_launch(2, 64, [&] { mclb_place(hbm, M, dkey, pkey, thr, 0, placed); });
        printf("poisoned %llu\n", placed[0]);
        u64 cap = chains * nu;
        u64 per_block = block / 32, grid = (chains + per_block - 1) / per_block;
        u64* state = alloc_words(chains * MCLB_STATE_WORDS);
        u64* slots = alloc_words(chains * nu);
        u64* finals = alloc_words(chains);
        u64* req = alloc_words(cap);
        u64* staged = alloc_words(cap * W);
        u64* ctr = alloc_words(8);
        u64* status = alloc_words(8);
        u64* flags = alloc_words(rounds);
        u64 staging_bytes = ((cap + chunk_lines - 1) / chunk_lines) * chunk_lines * b;
        unsigned char* staging = (unsigned char*)alloc_words(staging_bytes / 8);
        if (threads > 0 && mclb_pool_start(threads, nullptr)) return die("pool");
        mclb_ctx* x = mclb_ctx_new((uint64_t)(uintptr_t)host, M, (uint32_t)b, (uint64_t)(uintptr_t)staging,
                                   staging_bytes, chunk_lines, 0, cap, 2 * chunk_lines);
        if (!x) return die("ctx");
        if (argc == 16 && mclb_ctx_set_min_piece_lines(x, arg(argv, 15))) return die("min piece");
        int run = 0;
        for (u64 nonce : nonces) {
            mclb_cheat_cfg c;
            memset(&c, 0, sizeof c);
            c.cycle_fn = (uint64_t)(uintptr_t)CYCLE_KERNEL;
            c.grid = grid;
            c.block = block;
            c.region = (uint64_t)(uintptr_t)hbm;
            c.host_dev = (uint64_t)(uintptr_t)host;
            c.M = M;
            c.nonce = nonce;
            c.pkey = pkey;
            c.thr = thr;
            c.chains = chains;
            c.rounds = rounds;
            c.fanout = nu;
            c.state = (uint64_t)(uintptr_t)state;
            c.slots = (uint64_t)(uintptr_t)slots;
            c.finals = (uint64_t)(uintptr_t)finals;
            c.req_lines_dev = c.req_lines_host = (uint64_t)(uintptr_t)req;
            c.staged = (uint64_t)(uintptr_t)staged;
            c.counters = (uint64_t)(uintptr_t)ctr;
            c.status_dev = c.status_host = (uint64_t)(uintptr_t)status;
            c.round_flags = (uint64_t)(uintptr_t)flags;
            c.direct_max = direct_max;
            c.cap = cap;
            if (threads > 0 && mclb_pool_spin(1)) return die("spin");
            mclb_cheat_res r;
            if (mclb_cheat(x, &c, &r)) return die("cheat");
            if (threads > 0 && mclb_pool_spin(0)) return die("spin");
            u64 nslow = 0, ndirect = 0, nflag = 0;
            for (u64 i = 0; i < chains; i++) {
                nslow += state[i * MCLB_STATE_WORDS + 6];
                ndirect += state[i * MCLB_STATE_WORDS + 7];
            }
            for (u64 k = 0; k < rounds; k++) nflag += flags[k] ? 1 : 0;
            printf("run %d\n", run);
            printf("answer %016llx\n", r.answer);
            printf("cycles %llu\ndeliveries %llu\nrequests %llu\nmax_requests %llu\nbytes %llu\n", r.cycles,
                   r.deliveries, r.requests, r.max_requests, r.bytes);
            printf("worker_deliveries %llu\nsession_inside %llu\n", r.worker_deliveries, r.session_begun_inside);
            printf("workers_allowed %llu\nworkers_used_max %llu\nworkers_used_sum %llu\npiece_deliveries %llu\n",
                   r.workers_allowed, r.workers_used_max, r.workers_used_sum, r.piece_deliveries);
            printf("posted_chain_rounds %llu\ndirect_reads %llu\ndirect_chain_rounds %llu\noverflow %llu\n", ctr[3],
                   ctr[4], ctr[5], ctr[6]);
            printf("slow_total %llu\ndirect_total %llu\nslow_rounds %llu\n", nslow, ndirect, nflag);
            printf("counters_reset %d\n", (int)(ctr[0] == 0 && ctr[1] == 0 && ctr[2] == 0));
            for (u64 i = 0; i < chains; i++) printf("final %llu %016llx\n", i, finals[i]);
            for (u64 i = 0; i < chains; i++) printf("slow %llu %llu\n", i, state[i * MCLB_STATE_WORDS + 6]);
            for (int k = 3; k < 8; k++) ctr[k] = 0;
            for (u64 k = 0; k < rounds; k++) flags[k] = 0;
            run++;
        }
        mclb_ctx_free(x);
        mclb_pool_stop();
        printf("launches %llu\n", LAUNCHES);
        return 0;
    }
    if (what == "deliver") {
        if (argc < 12 || argc > 14) { fprintf(stderr, "bad args\n"); return 2; }
        u64 M = arg(argv, 2), seed = arg(argv, 3);
        std::vector<u64> nonces = list(argv[4]);
        u64 n = arg(argv, 5);
        int threads = (int)arg(argv, 6);
        u64 chunk_lines = arg(argv, 7), staging_lines = arg(argv, 8);
        int nstreams = (int)arg(argv, 9);
        emu_corrupt_at = (long long)strtoll(argv[10], nullptr, 10);
        int wait = (int)arg(argv, 11);
        u64 dkey = mcl_mix(seed ^ 0x5851F42D4C957F2DULL);
        u64 nw = M * W;
        u64* host = alloc_words(nw);
        emu_launch(2, 64, [&] { mcl_fill(host, nw, dkey); });
        u64* dst = alloc_words(n * W);
        u64* idx = alloc_words(n);
        unsigned char* staging = (unsigned char*)alloc_words(staging_lines * W);
        if (threads > 0 && mclb_pool_start(threads, nullptr)) return die("pool");
        mclb_ctx* x = mclb_ctx_new((uint64_t)(uintptr_t)host, M, (uint32_t)b, (uint64_t)(uintptr_t)staging,
                                   staging_lines * b, chunk_lines, nstreams, n,
                                   argc >= 14 ? arg(argv, 13) : 2 * chunk_lines);
        if (!x) return die("ctx");
        if (argc >= 13 && mclb_ctx_set_min_piece_lines(x, arg(argv, 12))) return die("min piece");
        printf("slots %llu\n", mclb_ctx_slots(x));
        int run = 0;
        for (u64 nonce : nonces) {
            memset(dst, 0, (size_t)(n * b));
            mclb_make_indices(idx, n, nonce, M);
            mclb_dstats s;
            if (threads > 0 && mclb_pool_spin(1)) return die("spin");
            if (mclb_deliver(x, idx, n, (uint64_t)(uintptr_t)dst, wait, &s, 0)) return die("deliver");
            if (threads > 0 && mclb_pool_spin(0)) return die("spin");
            u64 out[3] = {0, 0, 0};
            emu_launch(2, 64, [&] { mclb_verify(dst, n, M, nonce, dkey, host, 7, out); });
            printf("run %d\n", run);
            printf("bad %llu\nsampled %llu\nhost_bad %llu\n", out[0], out[1], out[2]);
            printf("chunks %llu\ncopies %llu\nworkers_used %llu\nby_workers %llu\nby_caller %llu\nring_wraps %llu\n",
                   s.chunks, s.copies, s.workers_used, s.by_workers, s.by_caller, s.ring_wraps);
            printf("workers_allowed %llu\npieces %llu\nmax_worker_lines %llu\n", s.workers_allowed, s.pieces,
                   s.max_worker_lines);
            printf("ordered %d\n", (int)(s.t_start <= s.t_gathered && s.t_gathered <= s.t_issued &&
                                         s.t_issued <= s.t_done));
            for (u64 j = 0; j < n && j < 4; j++) printf("index %llu %llu\n", j, idx[j]);
            run++;
        }
        mclb_ctx_free(x);
        mclb_pool_stop();
        printf("htod_calls %llu\n", HTOD_CALLS);
        return 0;
    }
    if (what == "handoff") {
        if (argc != 10) { fprintf(stderr, "bad args\n"); return 2; }
        u64 M = arg(argv, 2), seed = arg(argv, 3), njobs = arg(argv, 4), n = arg(argv, 5);
        u64 chunk_lines = arg(argv, 6), staging_lines = arg(argv, 7);
        int schedule = (int)arg(argv, 8);
        u64 timeout_ms = arg(argv, 9);
        u64 dkey = mcl_mix(seed ^ 0x5851F42D4C957F2DULL);
        u64 nw = M * W;
        u64* host = alloc_words(nw);
        emu_launch(2, 64, [&] { mcl_fill(host, nw, dkey); });
        u64* dst = alloc_words(n * W);
        u64* idx = alloc_words(n);
        unsigned char* staging = (unsigned char*)alloc_words(staging_lines * W);
        mclb_test_hook = emu_handoff_hook;
        H_mode.store(schedule);
        if (mclb_pool_start(1, nullptr)) return die("pool");
        mclb_ctx* x = mclb_ctx_new((uint64_t)(uintptr_t)host, M, (uint32_t)b, (uint64_t)(uintptr_t)staging,
                                   staging_lines * b, chunk_lines, 1, n, 2 * chunk_lines);
        if (!x) return die("ctx");
        if (mclb_ctx_set_workers(x, 1)) return die("workers");
        if (mclb_pool_spin(1)) return die("spin");
        int failed = 0;
        for (u64 k = 0; k < njobs; k++) {
            memset(dst, 0, (size_t)(n * b));
            mclb_make_indices(idx, n, mcl_mix(seed + 1000 + k), M);
            mclb_dstats s;
            auto t0 = std::chrono::steady_clock::now();
            int rc = mclb_deliver(x, idx, n, (uint64_t)(uintptr_t)dst, 1, &s, timeout_ms * 1000000ULL);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            u64 out[3] = {0, 0, 0};
            if (rc == 0) emu_launch(2, 64, [&] { mclb_verify(dst, n, M, mcl_mix(seed + 1000 + k), dkey, host, 7, out); });
            printf("run %llu\nrc %d\nby_workers %llu\nby_caller %llu\nworkers_used %llu\nbad %llu\nms %.3f\n", k, rc,
                   rc == 0 ? s.by_workers : 0ULL, rc == 0 ? s.by_caller : 0ULL, rc == 0 ? s.workers_used : 0ULL,
                   out[0], ms);
            if (rc) {
                printf("error %s\n", mclb_error());
                failed = 1;
                break;
            }
        }
        H_mode.store(0);
        mclb_pool_spin(0);
        mclb_ctx_free(x);
        mclb_pool_stop();
        printf("schedule_realised %d\n", (int)(schedule != 1 || (H_used.load() && H_paused.load() &&
                                                                 H_release.load() && H_decided.load() &&
                                                                 H_waits_failed.load() == 0)));
        printf("waits_failed %d\n", H_waits_failed.load());
        printf("failed %d\n", failed);
        return 0;
    }
    if (what == "pool") {
        if (argc != 4) { fprintf(stderr, "bad args\n"); return 2; }
        int n = (int)arg(argv, 2);
        int fail_at = (int)strtol(argv[3], nullptr, 10);
        mclb_test_hook = emu_pool_hook;
        mclb_test_fail_create_at = fail_at;
        int rc = mclb_pool_start(n, nullptr);
        printf("start_rc %d\n", rc);
        printf("error: %s\n", rc ? mclb_error() : "");
        printf("started_threads %d\nexited_threads %d\npool_size %d\n", P_started.load(), P_exited.load(),
               mclb_pool_size());
        mclb_pool_stop();
        printf("exited_after_stop %d\n", P_exited.load());
        mclb_test_fail_create_at = -1;
        int rc2 = mclb_pool_start(n, nullptr);
        printf("restart_rc %d\nrestart_size %d\n", rc2, mclb_pool_size());
        printf("restart_spin_rc %d\n", mclb_pool_spin(1));
        printf("restart_spinning %d\n", mclb_pool_spinning());
        mclb_pool_spin(0);
        mclb_pool_stop();
        printf("total_started %d\ntotal_exited %d\n", P_started.load(), P_exited.load());
        return 0;
    }
    if (what == "abort") {
        if (argc != 12) { fprintf(stderr, "bad args\n"); return 2; }
        u64 M = arg(argv, 2), seed = arg(argv, 3), n = arg(argv, 4);
        int threads = (int)arg(argv, 5);
        u64 chunk_lines = arg(argv, 6), staging_lines = arg(argv, 7);
        int nstreams = (int)arg(argv, 8), fault = (int)arg(argv, 9);
        u64 fail_nth = arg(argv, 10);
        int hold_ms = (int)arg(argv, 11);
        u64 dkey = mcl_mix(seed ^ 0x5851F42D4C957F2DULL);
        u64* host = alloc_words(M * W);
        emu_launch(2, 64, [&] { mcl_fill(host, M * W, dkey); });
        u64* dst = alloc_words(n * W);
        u64* idx = alloc_words(n);
        unsigned char* staging = (unsigned char*)alloc_words(staging_lines * W);
        int htod = fault == 1 || fault == 2, query = fault >= 3 && fault <= 5;
        emu_set_pending(1, htod ? fail_nth : 0, 0, fault == 2 || fault == 5, fault == 3);
        emu_fail_query_nth = query ? fail_nth : 0;
        mclb_test_gather_hook = emu_gather_hook;
        if (fault == 3) mclb_test_drain_ns = 100000000ull;
        if (fault == 6) {
            G_hold_ms.store(hold_ms);
            mclb_test_retire_ns = 50000000ull;
        }
        if (threads > 0 && mclb_pool_start(threads, nullptr)) return die("pool");
        mclb_ctx* x = mclb_ctx_new((uint64_t)(uintptr_t)host, M, (uint32_t)b, (uint64_t)(uintptr_t)staging,
                                   staging_lines * b, chunk_lines, nstreams, n, 2 * chunk_lines);
        if (!x) return die("ctx");
        if (mclb_ctx_set_min_piece_lines(x, 0)) return die("min piece");
        printf("slots %llu\n", mclb_ctx_slots(x));
        u64 nonce = mcl_mix(seed + 77);
        mclb_make_indices(idx, n, nonce, M);
        if (threads > 0 && mclb_pool_spin(1)) return die("spin");
        mclb_dstats s;
        auto t0 = std::chrono::steady_clock::now();
        int rc = mclb_deliver(x, idx, n, (uint64_t)(uintptr_t)dst, 1, &s, fault == 6 ? 20000000ull : 0);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("rc %d\n", rc);
        printf("error: %s\n", rc ? mclb_error() : "");
        printf("busy_after %d\npending_after %llu\nctx_unsafe %d\npool_unsafe %d\n", mclb_pool_busy(),
               emu_pending_total(), mclb_ctx_unsafe(x), mclb_pool_unsafe());
        printf("gather_violations %llu\ndriver_violations %llu\ngathers_after_fail %llu\nfailed %d\n", G_viol.load(),
               emu_violations, G_after_fail.load(), emu_failed.load());
        printf("ms %.3f\n", ms);
        u64 out[3] = {0, 0, 0};
        if (rc == 0) emu_launch(2, 64, [&] { mclb_verify(dst, n, M, nonce, dkey, host, 7, out); });
        printf("bad %llu\n", out[0]);
        if (rc == -1) {
            memset(dst, 0, (size_t)(n * b));
            u64 nonce2 = mcl_mix(seed + 78);
            mclb_make_indices(idx, n, nonce2, M);
            int rc2 = mclb_deliver(x, idx, n, (uint64_t)(uintptr_t)dst, 1, &s, 0);
            u64 out2[3] = {0, 0, 0};
            if (rc2 == 0) emu_launch(2, 64, [&] { mclb_verify(dst, n, M, nonce2, dkey, host, 7, out2); });
            printf("rc2 %d\nbad2 %llu\n", rc2, out2[0]);
            printf("gather_violations2 %llu\n", G_viol.load());
        }
        if (fault == 6) {
            std::this_thread::sleep_for(std::chrono::milliseconds(hold_ms + 200));
            printf("busy_later %d\n", mclb_pool_busy());
        }
        if (threads > 0 && !mclb_pool_unsafe()) mclb_pool_spin(0);
        printf("free_rc %d\n", mclb_ctx_free(x));
        printf("stop_rc %d\n", mclb_pool_stop());
        printf("pending_end %llu\n", emu_pending_total());
        fflush(stdout);
        _exit(0);
    }
    if (what == "bulk") {
        if (argc != 4) { fprintf(stderr, "bad args\n"); return 2; }
        u64 bytes = arg(argv, 2);
        int nstreams = (int)arg(argv, 3);
        unsigned char* h = (unsigned char*)alloc_words(bytes / 8 + 1);
        unsigned char* d = (unsigned char*)alloc_words(bytes / 8 + 1);
        for (u64 k = 0; k < bytes; k++) h[k] = (unsigned char)(k * 131u + 7u);
        unsigned char* staging = (unsigned char*)alloc_words(64);
        mclb_ctx* x = mclb_ctx_new((uint64_t)(uintptr_t)h, bytes / 64, 64, (uint64_t)(uintptr_t)staging, 512, 8,
                                   nstreams, 8, 16);
        if (!x) return die("ctx");
        mclb_bulk_res r;
        if (mclb_bulk(x, (uint64_t)(uintptr_t)d, (uint64_t)(uintptr_t)h, bytes, 0, nstreams, &r)) return die("bulk");
        printf("h2d_same %d\nparts %llu\n", (int)(memcmp(h, d, (size_t)bytes) == 0), r.parts);
        for (u64 k = 0; k < bytes; k++) d[k] ^= 0xffu;
        if (mclb_bulk(x, (uint64_t)(uintptr_t)d, (uint64_t)(uintptr_t)h, bytes, 1, nstreams, &r)) return die("bulk");
        int inverted = 1;
        for (u64 k = 0; k < bytes; k++) inverted &= h[k] == (unsigned char)((k * 131u + 7u) ^ 0xffu);
        printf("d2h_same %d\n", inverted);
        printf("event_ms_positive %d\n", (int)(r.event_ms > 0));
        int bad = mclb_bulk(x, (uint64_t)(uintptr_t)d, (uint64_t)(uintptr_t)h, bytes, 0, nstreams + 1, &r);
        printf("refused_more_streams %d\n", (int)(bad != 0));
        unsigned long long before = (unsigned long long)emu_pending_total();
        int rc_size = mclb_bulk(x, (uint64_t)(uintptr_t)d, (uint64_t)(uintptr_t)h, bytes + 64, 0, nstreams, &r);
        int rc_zero = mclb_bulk(x, (uint64_t)(uintptr_t)d, (uint64_t)(uintptr_t)h, 0, 0, nstreams, &r);
        int rc_dir2 = mclb_bulk(x, (uint64_t)(uintptr_t)d, (uint64_t)(uintptr_t)h, bytes, 2, nstreams, &r);
        int rc_dirm = mclb_bulk(x, (uint64_t)(uintptr_t)d, (uint64_t)(uintptr_t)h, bytes, -1, nstreams, &r);
        int rc_nores = mclb_bulk(x, (uint64_t)(uintptr_t)d, (uint64_t)(uintptr_t)h, bytes, 0, nstreams, nullptr);
        printf("rc_bad_size %d\nrc_zero_size %d\nrc_dir_2 %d\nrc_dir_minus1 %d\nrc_no_result %d\n", rc_size, rc_zero,
               rc_dir2, rc_dirm, rc_nores);
        printf("refused_submitted_nothing %d\nsafe_after_refusals %d\n",
               (int)((unsigned long long)emu_pending_total() == before), (int)(mclb_ctx_unsafe(x) == 0));
        for (u64 k = 0; k < bytes; k++) d[k] = 0;
        int ok_after = mclb_bulk(x, (uint64_t)(uintptr_t)d, (uint64_t)(uintptr_t)h, bytes, 0, nstreams, &r) == 0 &&
                       memcmp(h, d, (size_t)bytes) == 0;
        printf("valid_after_refusals %d\n", ok_after);
        mclb_ctx_free(x);
        return 0;
    }
    return 2;
}
