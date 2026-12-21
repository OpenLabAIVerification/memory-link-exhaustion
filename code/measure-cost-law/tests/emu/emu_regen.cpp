#include "cuda_shim.h"
#include "../../mcl/kernels.cu"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if MCL_DETECT != 2
#error "emu_regen is the regen module's emulator: build it with -DMCL_DETECT=2"
#endif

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
    if (what == "philox") {
        if (argc != 8) { fprintf(stderr, "bad args\n"); return 2; }
        u32 c0 = (u32)arg(argv, 2), c1 = (u32)arg(argv, 3), c2 = (u32)arg(argv, 4), c3 = (u32)arg(argv, 5);
        u32 k0 = (u32)arg(argv, 6), k1 = (u32)arg(argv, 7);
        mcl_philox4x32_10(c0, c1, c2, c3, k0, k1);
        printf("%08x %08x %08x %08x\n", c0, c1, c2, c3);
        return 0;
    }
    if (what == "fill") {
        if (argc != 4) { fprintf(stderr, "bad args\n"); return 2; }
        u64 M = arg(argv, 2), pk = arg(argv, 3);
        u64* region = alloc_words(M * MCL_W);
        emu_launch(2, 32, [&] { mcl_fill_pad(region, M, pk); });
        for (u64 g = 0; g < M * MCL_W; ++g) printf("%016llx\n", region[g]);
        return 0;
    }
    if (what == "chase") {
        if (argc != 13) { fprintf(stderr, "bad args\n"); return 2; }
        std::string mode = argv[2];
        u64 M = arg(argv, 3), pk = arg(argv, 4), nonce = arg(argv, 5);
        u32 c = (u32)arg(argv, 6), rounds = (u32)arg(argv, 7), nu = (u32)arg(argv, 8), block = (u32)arg(argv, 9);
        u64 pkey = arg(argv, 10), thr = arg(argv, 11), poison_thr = arg(argv, 12);
        u64* region = alloc_words(M * MCL_W);
        emu_launch(3, 64, [&] { mcl_fill_pad(region, M, pk); });
        u64 poisoned = 0;
        for (u64 a = 0; a < M; ++a) {
            if (mcl_mix(a ^ pkey) < poison_thr) {
                for (int j = 0; j < MCL_W; ++j) region[a * MCL_W + j] = 0xDEADBEEF00000000ULL ^ (a * 31 + (u64)j);
                ++poisoned;
            }
        }
        std::vector<u64> finals(c, 0), counts(c, 0);
        if (mode == "thread") {
            unsigned grid = (unsigned)((c + block - 1) / block);
            emu_launch(grid, block, [&] {
                mcl_chase_thread(region, pk, M, nonce, c, rounds, nu, pkey, thr, finals.data(), counts.data());
            });
        } else {
            unsigned per_block = block / 32;
            unsigned grid = (unsigned)((c + per_block - 1) / per_block);
            emu_launch(grid, block, [&] {
                mcl_chase_warp(region, pk, M, nonce, c, rounds, nu, pkey, thr, finals.data(), counts.data());
            });
        }
        u64 ans = 0;
        emu_launch((unsigned)((c + 63) / 64), 64, [&] { mcl_answer(finals.data(), c, &ans); });
        printf("answer %016llx\n", ans);
        printf("poisoned %llu\n", poisoned);
        for (u32 i = 0; i < c; ++i) printf("final %u %016llx\n", i, finals[i]);
        for (u32 i = 0; i < c; ++i) printf("slow %u %llu\n", i, counts[i]);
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
    return 2;
}
