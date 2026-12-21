#ifndef LINE_WORDS
#error "LINE_WORDS (words of 8 bytes per line: 8, 16 or 32) must be defined"
#endif
#ifndef MCL_DETECT
#define MCL_DETECT 0
#endif
#ifndef SLOT_BATCH
#define SLOT_BATCH (32 / LINE_WORDS)
#endif

#define MCL_W LINE_WORDS

typedef unsigned long long u64;
typedef unsigned int u32;

#define MCL_GOLDEN 0x9E3779B97F4A7C15ULL
#define MCL_M1 0xBF58476D1CE4E5B9ULL
#define MCL_M2 0x94D049BB133111EBULL
#define MCL_K_CHAIN 0xE7037ED1A0B428DBULL
#define MCL_K_ADDR 0xD6E8FEB86659FD93ULL
#define MCL_K_SLOT 0xA0761D6478BD642FULL
#define MCL_K_OUT 0x8EBC6AF09C88C6E3ULL

__device__ __forceinline__ u64 mcl_mix(u64 z) {
    z = (z ^ (z >> 30)) * MCL_M1;
    z = (z ^ (z >> 27)) * MCL_M2;
    return z ^ (z >> 31);
}

__device__ __forceinline__ u64 mcl_chain_init(u64 nonce, u64 i) {
    return mcl_mix(nonce ^ mcl_mix((i + 1ULL) * MCL_K_CHAIN));
}

#ifdef MCL_EMULATION
#else
__device__ __forceinline__ u64 mcl_clock(void) {
    u64 t;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) : : "memory");
    return t;
}
__device__ __forceinline__ u64 mcl_gtimer(void) {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : : "memory");
    return t;
}
__device__ __forceinline__ u64 mcl_clock_after(u64 x, u64 zero) {
    u64 t;
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 ".reg .u64 m;\n\t"
                 "and.b64 m, %1, %2;\n\t"
                 "setp.ne.u64 p, m, 1;\n\t"
                 "mov.u64 %0, 0;\n\t"
                 "@p mov.u64 %0, %%clock64;\n\t"
                 "}" : "=l"(t) : "l"(x), "l"(zero) : "memory");
    return t;
}
#endif

struct alignas(16) mcl_u64x2 {
    u64 x, y;
};

__device__ __forceinline__ void mcl_load_line(const u64* __restrict__ base, u64 a, u64* w) {
    const mcl_u64x2* p = reinterpret_cast<const mcl_u64x2*>(base + a * (u64)MCL_W);
#pragma unroll
    for (int k = 0; k < MCL_W / 2; ++k) {
        mcl_u64x2 q = p[k];
        w[2 * k] = q.x;
        w[2 * k + 1] = q.y;
    }
}

__device__ __forceinline__ u64 mcl_digest(const u64* w) {
    u64 d = 0;
#pragma unroll
    for (int j = 0; j < MCL_W; ++j) d = mcl_mix(d ^ w[j]);
    return d;
}

__device__ __forceinline__ u64 mcl_round_acc(const u64* __restrict__ region,
                                             const u64* __restrict__ slow_region,
                                             u64 M, u64 v, u32 start, u32 stride, u32 nu,
                                             u64 place_key, u64 thr, u64* nslow) {
#if !MCL_DETECT
    (void)slow_region; (void)place_key; (void)thr; (void)nslow;
#endif
    u64 acc = 0;
    for (u32 s0 = start; s0 < nu; s0 += stride * SLOT_BATCH) {
        u64 w[SLOT_BATCH][MCL_W];
#pragma unroll
        for (u32 u = 0; u < SLOT_BATCH; ++u) {
            u32 s = s0 + u * stride;
            if (s < nu) {
                u64 a = mcl_mix(v ^ ((u64)(s + 1) * MCL_K_ADDR)) % M;
                const u64* base = region;
#if MCL_DETECT
                if (mcl_mix(a ^ place_key) < thr) {
                    base = slow_region;
                    *nslow += 1;
                }
#endif
                mcl_load_line(base, a, w[u]);
            }
        }
#pragma unroll
        for (u32 u = 0; u < SLOT_BATCH; ++u) {
            u32 s = s0 + u * stride;
            if (s < nu) acc ^= mcl_mix(mcl_digest(w[u]) ^ ((u64)(s + 1) * MCL_K_SLOT));
        }
    }
    return acc;
}

extern "C" __global__ void mcl_fill(u64* region, u64 n_words, u64 data_key) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x; g < n_words; g += stride)
        region[g] = mcl_mix(data_key + (g + 1ULL) * MCL_GOLDEN);
}

#if MCL_DETECT != 2
extern "C" __global__ void mcl_chase_thread(const u64* region, const u64* slow_region, u64 M,
                                            u64 nonce, u32 c, u32 rounds, u32 nu,
                                            u64 place_key, u64 thr, u64* finals,
                                            u64* slow_counts) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c) return;
    u64 v = mcl_chain_init(nonce, i);
    u64 nslow = 0;
    for (u32 r = 0; r < rounds; ++r) {
        u64 acc = mcl_round_acc(region, slow_region, M, v, 0, 1, nu, place_key, thr, &nslow);
        v = mcl_mix(v ^ acc);
    }
    finals[i] = v;
#if MCL_DETECT
    slow_counts[i] = nslow;
#else
    (void)slow_counts;
#endif
}

extern "C" __global__ void mcl_chase_warp(const u64* region, const u64* slow_region, u64 M,
                                          u64 nonce, u32 c, u32 rounds, u32 nu,
                                          u64 place_key, u64 thr, u64* finals,
                                          u64* slow_counts) {
    u64 gt = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 i = gt >> 5;
    u32 lane = threadIdx.x & 31u;
    if (i >= c) return;
    u64 v = mcl_chain_init(nonce, i);
    u64 nslow = 0;
    for (u32 r = 0; r < rounds; ++r) {
        u64 acc = mcl_round_acc(region, slow_region, M, v, lane, 32u, nu, place_key, thr, &nslow);
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, m);
        v = mcl_mix(v ^ acc);
    }
#if MCL_DETECT
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) nslow += __shfl_xor_sync(0xffffffffu, nslow, m);
#else
    (void)slow_counts;
#endif
    if (lane == 0) {
        finals[i] = v;
#if MCL_DETECT
        slow_counts[i] = nslow;
#endif
    }
}
#endif  // MCL_DETECT != 2

#if MCL_DETECT == 2
#define MCL_PHILOX_M0 0xD2511F53u
#define MCL_PHILOX_M1 0xCD9E8D57u
#define MCL_PHILOX_W0 0x9E3779B9u
#define MCL_PHILOX_W1 0xBB67AE85u

__device__ __forceinline__ void mcl_philox4x32_10(u32& c0, u32& c1, u32& c2, u32& c3, u32 k0, u32 k1) {
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        if (r) {
            k0 += MCL_PHILOX_W0;
            k1 += MCL_PHILOX_W1;
        }
        u64 p0 = (u64)MCL_PHILOX_M0 * (u64)c0;
        u64 p1 = (u64)MCL_PHILOX_M1 * (u64)c2;
        u32 n0 = (u32)(p1 >> 32) ^ c1 ^ k0;
        u32 n2 = (u32)(p0 >> 32) ^ c3 ^ k1;
        c1 = (u32)p1;
        c3 = (u32)p0;
        c0 = n0;
        c2 = n2;
    }
}

__device__ __forceinline__ void mcl_pad_line(u64 pad_key, u64 a, u64* w) {
    u32 k0 = (u32)pad_key, k1 = (u32)(pad_key >> 32);
#pragma unroll
    for (int j = 0; j < MCL_W / 2; ++j) {
        u32 c0 = (u32)j, c1 = 0u, c2 = (u32)a, c3 = (u32)(a >> 32);
        mcl_philox4x32_10(c0, c1, c2, c3, k0, k1);
        w[2 * j] = (u64)c0 | ((u64)c1 << 32);
        w[2 * j + 1] = (u64)c2 | ((u64)c3 << 32);
    }
}

extern "C" __global__ void mcl_fill_pad(u64* region, u64 M, u64 pad_key) {
    u32 k0 = (u32)pad_key, k1 = (u32)(pad_key >> 32);
    u64 n = M * (u64)(MCL_W / 2);
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x; g < n; g += stride) {
        u64 a = g / (u64)(MCL_W / 2);
        u32 j = (u32)(g % (u64)(MCL_W / 2));
        u32 c0 = j, c1 = 0u, c2 = (u32)a, c3 = (u32)(a >> 32);
        mcl_philox4x32_10(c0, c1, c2, c3, k0, k1);
        region[a * (u64)MCL_W + 2 * j] = (u64)c0 | ((u64)c1 << 32);
        region[a * (u64)MCL_W + 2 * j + 1] = (u64)c2 | ((u64)c3 << 32);
    }
}

__device__ __forceinline__ u64 mcl_round_acc_regen(const u64* __restrict__ region, u64 pad_key, u64 M, u64 v,
                                                   u32 start, u32 stride, u32 nu, u64 place_key, u64 thr,
                                                   u64* nslow) {
    u64 acc = 0;
    for (u32 s0 = start; s0 < nu; s0 += stride * SLOT_BATCH) {
        u64 w[SLOT_BATCH][MCL_W];
#pragma unroll
        for (u32 u = 0; u < SLOT_BATCH; ++u) {
            u32 s = s0 + u * stride;
            if (s < nu) {
                u64 a = mcl_mix(v ^ ((u64)(s + 1) * MCL_K_ADDR)) % M;
                if (mcl_mix(a ^ place_key) < thr) {
                    mcl_pad_line(pad_key, a, w[u]);
                    *nslow += 1;
                } else {
                    mcl_load_line(region, a, w[u]);
                }
            }
        }
#pragma unroll
        for (u32 u = 0; u < SLOT_BATCH; ++u) {
            u32 s = s0 + u * stride;
            if (s < nu) acc ^= mcl_mix(mcl_digest(w[u]) ^ ((u64)(s + 1) * MCL_K_SLOT));
        }
    }
    return acc;
}

extern "C" __global__ void mcl_chase_thread(const u64* region, u64 pad_key, u64 M,
                                            u64 nonce, u32 c, u32 rounds, u32 nu,
                                            u64 place_key, u64 thr, u64* finals,
                                            u64* slow_counts) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c) return;
    u64 v = mcl_chain_init(nonce, i);
    u64 nslow = 0;
    for (u32 r = 0; r < rounds; ++r) {
        u64 acc = mcl_round_acc_regen(region, pad_key, M, v, 0, 1, nu, place_key, thr, &nslow);
        v = mcl_mix(v ^ acc);
    }
    finals[i] = v;
    slow_counts[i] = nslow;
}

extern "C" __global__ void mcl_chase_warp(const u64* region, u64 pad_key, u64 M,
                                          u64 nonce, u32 c, u32 rounds, u32 nu,
                                          u64 place_key, u64 thr, u64* finals,
                                          u64* slow_counts) {
    u64 gt = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 i = gt >> 5;
    u32 lane = threadIdx.x & 31u;
    if (i >= c) return;
    u64 v = mcl_chain_init(nonce, i);
    u64 nslow = 0;
    for (u32 r = 0; r < rounds; ++r) {
        u64 acc = mcl_round_acc_regen(region, pad_key, M, v, lane, 32u, nu, place_key, thr, &nslow);
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, m);
        v = mcl_mix(v ^ acc);
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) nslow += __shfl_xor_sync(0xffffffffu, nslow, m);
    if (lane == 0) {
        finals[i] = v;
        slow_counts[i] = nslow;
    }
}
#endif  // MCL_DETECT == 2

extern "C" __global__ void mcl_hold(u64 hold_ns, u64 cycle_cap, u64* out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    u64 g0 = mcl_gtimer();
    u64 c0 = mcl_clock();
    u64 g = g0;
    u64 how = 1ULL;
    for (;;) {
        g = mcl_gtimer();
        if (g - g0 >= hold_ns) break;
        if (mcl_clock() - c0 >= cycle_cap) { how = 2ULL; break; }
    }
    out[0] = g0;
    out[1] = g;
    out[2] = how;
}

extern "C" __global__ void mcl_answer(const u64* finals, u32 c, u64* answer) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 x = 0;
    if (i < c) x = mcl_mix(finals[i] ^ ((i + 1ULL) * MCL_K_OUT));
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) x ^= __shfl_xor_sync(0xffffffffu, x, m);
    if ((threadIdx.x & 31u) == 0 && x != 0ULL) atomicXor(answer, x);
}

extern "C" __global__ void mcl_count_slow(u64 M, u64 place_key, u64 thr, u64* count) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    u64 n = 0;
    for (u64 a = (u64)blockIdx.x * blockDim.x + threadIdx.x; a < M; a += stride)
        n += (mcl_mix(a ^ place_key) < thr) ? 1ULL : 0ULL;
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) n += __shfl_xor_sync(0xffffffffu, n, m);
    if ((threadIdx.x & 31u) == 0 && n != 0ULL) atomicAdd(count, n);
}

extern "C" __global__ void mcl_latency(const u64* region, u64 M, u64 nonce, u32 n_warm,
                                       u32 n_reads, u64* cycles_out, u64* info) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    __shared__ u64 sh[2];
    volatile u64* shv = sh;

    const u64 zero = (u64)(n_warm >> 31);
    u64 ovh = ~0ULL;
    for (int k = 0; k < 256; ++k) {
        shv[1] = (u64)k;
        u64 t0 = mcl_clock();
        u64 y = (u64)k + (t0 & zero);
        shv[0] = y;
        u64 t1 = mcl_clock_after(y, zero);
        if (t1 - t0 < ovh) ovh = t1 - t0;
    }

    u64 v = mcl_chain_init(nonce, 0);
    u64 w[MCL_W];
    u64 clk_start = 0, gt_start = 0;
    u32 total = n_warm + n_reads;
    for (u32 k = 0; k < total; ++k) {
        if (k == n_warm) {
            gt_start = mcl_gtimer();
            clk_start = mcl_clock();
        }
        u64 a = mcl_mix(v ^ MCL_K_ADDR) % M;
        shv[1] = a;
        u64 t0 = mcl_clock();
        mcl_load_line(region, a + (t0 & zero), w);
        u64 x = 0;
#pragma unroll
        for (int j = 0; j < MCL_W; ++j) x ^= w[j];
        shv[0] = x;
        u64 t1 = mcl_clock_after(x, zero);
        v = mcl_mix(v ^ mcl_mix(mcl_digest(w) ^ MCL_K_SLOT));
        if (k >= n_warm) cycles_out[k - n_warm] = t1 - t0;
    }
    u64 clk_end = mcl_clock();
    u64 gt_end = mcl_gtimer();
    info[0] = v;
    info[1] = clk_start;
    info[2] = clk_end;
    info[3] = gt_start;
    info[4] = gt_end;
    info[5] = ovh;
}
