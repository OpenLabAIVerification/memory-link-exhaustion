#include "cuda_shim.h"
#include "../../mcl/kernels.cu"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static unsigned long long arg(char** argv, int i) { return strtoull(argv[i], nullptr, 10); }

static u64* alloc_words(u64 n) {
    void* p = nullptr;
    if (posix_memalign(&p, 256, (size_t)(n * 8 ? n * 8 : 8)) != 0) {
        fprintf(stderr, "alloc failed\n");
        exit(2);
    }
    memset(p, 0, (size_t)(n * 8));
    return (u64*)p;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string what = argv[1];
    if (what == "chase") {
        if (argc != 13) { fprintf(stderr, "bad args\n"); return 2; }
        std::string mode = argv[2];
        u64 M = arg(argv, 3), dkey = arg(argv, 4), nonce = arg(argv, 5);
        u32 c = (u32)arg(argv, 6), rounds = (u32)arg(argv, 7), nu = (u32)arg(argv, 8);
        u32 block = (u32)arg(argv, 9);
        u64 pkey = arg(argv, 10), thr = arg(argv, 11);
        std::string slow_mode = argv[12];
        u64 nw = M * MCL_W;
        u64* region = alloc_words(nw);
        u64* slow = alloc_words(nw);
        emu_launch(2, 64, [&] { mcl_fill(region, nw, dkey); });
        if (slow_mode == "same") emu_launch(3, 32, [&] { mcl_fill(slow, nw, dkey); });
        std::vector<u64> finals(c, 0);
        std::vector<u64> counts(c, 0);
        if (mode == "thread") {
            unsigned grid = (unsigned)((c + block - 1) / block);
            emu_launch(grid, block, [&] {
                mcl_chase_thread(region, slow, M, nonce, c, rounds, nu, pkey, thr, finals.data(), counts.data());
            });
        } else {
            unsigned per_block = block / 32;
            unsigned grid = (unsigned)((c + per_block - 1) / per_block);
            emu_launch(grid, block, [&] {
                mcl_chase_warp(region, slow, M, nonce, c, rounds, nu, pkey, thr, finals.data(), counts.data());
            });
        }
        u64 ans = 0;
        emu_launch((unsigned)((c + 63) / 64), 64, [&] { mcl_answer(finals.data(), c, &ans); });
        printf("answer %016llx\n", ans);
        for (u32 i = 0; i < c; ++i) printf("final %u %016llx\n", i, finals[i]);
        for (u32 i = 0; i < c; ++i) printf("slow %u %llu\n", i, counts[i]);
        return 0;
    }
    if (what == "latency") {
        if (argc != 7) { fprintf(stderr, "bad args\n"); return 2; }
        u64 M = arg(argv, 2), dkey = arg(argv, 3), nonce = arg(argv, 4);
        u32 n_warm = (u32)arg(argv, 5), n_reads = (u32)arg(argv, 6);
        u64 nw = M * MCL_W;
        u64* region = alloc_words(nw);
        emu_launch(1, 64, [&] { mcl_fill(region, nw, dkey); });
        std::vector<u64> cycles(n_reads, 0);
        u64 info[6] = {0, 0, 0, 0, 0, 0};
        emu_launch(1, 32, [&] { mcl_latency(region, M, nonce, n_warm, n_reads, cycles.data(), info); });
        printf("final %016llx\n", info[0]);
        u32 nonzero = 0;
        for (u32 k = 0; k < n_reads; ++k) nonzero += cycles[k] != 0;
        printf("cycles_nonzero %u\n", nonzero);
        printf("clock_ordered %d\n", (int)(info[2] > info[1] && info[4] > info[3]));
        return 0;
    }
    if (what == "count") {
        if (argc != 5) { fprintf(stderr, "bad args\n"); return 2; }
        u64 M = arg(argv, 2), pkey = arg(argv, 3), thr = arg(argv, 4);
        u64 count = 0;
        emu_launch(3, 64, [&] { mcl_count_slow(M, pkey, thr, &count); });
        printf("count %llu\n", count);
        return 0;
    }
    if (what == "hold") {
        if (argc != 4) { fprintf(stderr, "bad args\n"); return 2; }
        u64 hold_ns = arg(argv, 2), cap = arg(argv, 3);
        u64 out[3] = {0, 0, 0};
        emu_launch(1, 32, [&] { mcl_hold(hold_ns, cap, out); });
        printf("held_ns %llu\nhow %llu\n", out[1] - out[0], out[2]);
        return 0;
    }
    if (what == "fill") {
        if (argc != 4) { fprintf(stderr, "bad args\n"); return 2; }
        u64 nw = arg(argv, 2), dkey = arg(argv, 3);
        u64* region = alloc_words(nw);
        emu_launch(2, 32, [&] { mcl_fill(region, nw, dkey); });
        for (u64 g = 0; g < nw; ++g) printf("%016llx\n", region[g]);
        return 0;
    }
    return 2;
}
