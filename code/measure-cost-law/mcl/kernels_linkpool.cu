#define MCL_K_BUF 0x3C6EF372FE94F82BULL

extern "C" __global__ void mcl_lp_head(const volatile u64* head_host, u64* head_dev) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    head_dev[0] = head_host[0];
}

__device__ __forceinline__ u64 mcl_lp_round_acc(const u64* __restrict__ region, u64 M,
                                                const u64* __restrict__ ring, const u64* __restrict__ pool,
                                                u64 v, u32 start, u32 stride, u32 nu, u32 kb,
                                                u64 i_lo, u64 n_read, u64 win_lines, u64 R, u64 NP,
                                                u64 skip_key, u64 skip_thr, u32 skip_all, u64* nod) {
    u64 acc = 0;
    for (u32 s0 = start; s0 < nu; s0 += stride * SLOT_BATCH) {
        u64 w[SLOT_BATCH][MCL_W];
#pragma unroll
        for (u32 u = 0; u < SLOT_BATCH; ++u) {
            u32 s = s0 + u * stride;
            if (s < nu) {
                const u64* base;
                u64 a;
                if (s < kb) {
                    u64 x = mcl_mix(v ^ ((u64)(s + 1) * MCL_K_BUF)) % (n_read * win_lines);
                    u64 i = i_lo + x / win_lines;
                    u64 l = x % win_lines;
                    if (skip_all || mcl_mix(i ^ skip_key) < skip_thr) {
                        base = pool;
                        a = (i % NP) * win_lines + l;
                        *nod += 1;
                    } else {
                        base = ring;
                        a = (i % R) * win_lines + l;
                    }
                } else {
                    base = region;
                    a = mcl_mix(v ^ ((u64)(s + 1) * MCL_K_ADDR)) % M;
                }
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

extern "C" __global__ void mcl_lp_chase_thread(const u64* region, u64 M, const u64* ring, const u64* pool,
                                               const u64* head_dev, u64 nonce, u32 c, u32 rounds, u32 nu, u32 kb,
                                               u64 n_read, u64 win_lines, u64 R, u64 NP,
                                               u64 skip_key, u64 skip_thr, u32 skip_all,
                                               u64* finals, u64* ondemand) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c) return;
    u64 i_lo = head_dev[0] + 1ULL - n_read;
    u64 v = mcl_chain_init(nonce, i);
    u64 nod = 0;
    for (u32 r = 0; r < rounds; ++r) {
        u64 acc = mcl_lp_round_acc(region, M, ring, pool, v, 0, 1, nu, kb, i_lo, n_read, win_lines, R, NP,
                                   skip_key, skip_thr, skip_all, &nod);
        v = mcl_mix(v ^ acc);
    }
    finals[i] = v;
    ondemand[i] = nod;
}

extern "C" __global__ void mcl_lp_chase_warp(const u64* region, u64 M, const u64* ring, const u64* pool,
                                             const u64* head_dev, u64 nonce, u32 c, u32 rounds, u32 nu, u32 kb,
                                             u64 n_read, u64 win_lines, u64 R, u64 NP,
                                             u64 skip_key, u64 skip_thr, u32 skip_all,
                                             u64* finals, u64* ondemand) {
    u64 gt = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 i = gt >> 5;
    u32 lane = threadIdx.x & 31u;
    if (i >= c) return;
    u64 i_lo = head_dev[0] + 1ULL - n_read;
    u64 v = mcl_chain_init(nonce, i);
    u64 nod = 0;
    for (u32 r = 0; r < rounds; ++r) {
        u64 acc = mcl_lp_round_acc(region, M, ring, pool, v, lane, 32u, nu, kb, i_lo, n_read, win_lines, R, NP,
                                   skip_key, skip_thr, skip_all, &nod);
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, m);
        v = mcl_mix(v ^ acc);
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) nod += __shfl_xor_sync(0xffffffffu, nod, m);
    if (lane == 0) {
        finals[i] = v;
        ondemand[i] = nod;
    }
}
