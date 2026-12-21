#include "cuda_shim.h"
#include "../../mcl/kernels.cu"
#include "../../mcl/kernels_linkpool.cu"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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
    if (argc != 19 && argc != 20) {
        fprintf(stderr, "bad args (%d)\n", argc);
        return 2;
    }
    std::string mode = argv[1];
    u64 M = arg(argv, 2), dkey = arg(argv, 3), pkey = arg(argv, 4), NP = arg(argv, 5), wl = arg(argv, 6);
    u64 R = arg(argv, 7), n_read = arg(argv, 8), head = arg(argv, 9), nonce = arg(argv, 10);
    u32 c = (u32)arg(argv, 11), rounds = (u32)arg(argv, 12), nu = (u32)arg(argv, 13), kb = (u32)arg(argv, 14);
    u32 block = (u32)arg(argv, 15);
    u64 skip_key = arg(argv, 16), skip_thr = arg(argv, 17);
    u32 skip_all = (u32)arg(argv, 18);
    if (head + 1 < n_read || n_read > R) {
        fprintf(stderr, "bad head/n_read\n");
        return 2;
    }
    u64 win_words = wl * MCL_W;
    u64* region = alloc_words(M * MCL_W);
    u64* pool = alloc_words(NP * win_words);
    u64* ring = alloc_words(R * win_words);
    emu_launch(2, 64, [&] { mcl_fill(region, M * MCL_W, dkey); });
    emu_launch(2, 64, [&] { mcl_fill(pool, NP * win_words, pkey); });
    emu_launch(2, 64, [&] { mcl_fill(ring, R * win_words, pkey ^ 0xA5A5A5A5A5A5A5A5ULL); });
    u64 i_lo = head + 1 - n_read;
    u64 ring_thr = argc == 20 ? arg(argv, 19) : skip_thr;
    u32 ring_all = argc == 20 ? 0u : skip_all;
    for (u64 i = i_lo; i <= head; ++i) {
        bool skipped = ring_all || mcl_mix(i ^ skip_key) < ring_thr;
        if (!skipped) memcpy(ring + (i % R) * win_words, pool + (i % NP) * win_words, (size_t)(win_words * 8));
    }
    u64 head_host = head;
    u64 head_dev = 0;
    emu_launch(1, 32, [&] { mcl_lp_head(&head_host, &head_dev); });
    std::vector<u64> finals(c, 0), od(c, 0);
    if (mode == "thread") {
        unsigned grid = (unsigned)((c + block - 1) / block);
        emu_launch(grid, block, [&] {
            mcl_lp_chase_thread(region, M, ring, pool, &head_dev, nonce, c, rounds, nu, kb, n_read, wl, R, NP,
                                skip_key, skip_thr, skip_all, finals.data(), od.data());
        });
    } else {
        unsigned per_block = block / 32;
        unsigned grid = (unsigned)((c + per_block - 1) / per_block);
        emu_launch(grid, block, [&] {
            mcl_lp_chase_warp(region, M, ring, pool, &head_dev, nonce, c, rounds, nu, kb, n_read, wl, R, NP,
                              skip_key, skip_thr, skip_all, finals.data(), od.data());
        });
    }
    u64 ans = 0;
    emu_launch((unsigned)((c + 63) / 64), 64, [&] { mcl_answer(finals.data(), c, &ans); });
    printf("answer %016llx\n", ans);
    for (u32 i = 0; i < c; ++i) printf("final %u %016llx\n", i, finals[i]);
    for (u32 i = 0; i < c; ++i) printf("ondemand %u %llu\n", i, od[i]);
    return 0;
}
