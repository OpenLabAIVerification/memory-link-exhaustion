#ifndef MCLB_MAX_FANOUT
#define MCLB_MAX_FANOUT 1024
#endif
#define MCLB_K_IDX 0x9C6E6C4E3A0F2D57ULL
#define MCLB_STATE_WORDS 8

#ifdef MCL_EMULATION
#else
__device__ __forceinline__ void mclb_fence_system(void) { __threadfence_system(); }
__device__ __forceinline__ void mclb_fence(void) { __threadfence(); }
#endif

struct mclb_args {
    u64 region, host_dev, M, nonce, pkey, thr;
    u64 chains, rounds, fanout, nwarps;
    u64 state, slots, finals, req_lines;
    u64 staged, counters, status, round_flags;
    u64 seq, first, direct_max, cap, pad0, pad1;
};

__device__ __forceinline__ u64 mclb_term(const u64* w, u32 s) {
    return mcl_mix(mcl_digest(w) ^ ((u64)(s + 1) * MCL_K_SLOT));
}

__device__ __forceinline__ u64 mclb_xor_warp(u64 x) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) x ^= __shfl_xor_sync(0xffffffffu, x, m);
    return x;
}

__device__ __forceinline__ u32 mclb_sum_warp(u32 x) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) x += __shfl_xor_sync(0xffffffffu, x, m);
    return x;
}

extern "C" __global__ void mclb_cycle(const mclb_args a) {
    const u64 gt = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 i = gt >> 5;
    const u32 lane = threadIdx.x & 31u;
    u64* ctr = (u64*)a.counters;
    const u32 nu = (u32)a.fanout;
    if (i < a.chains) {
        u64* st = (u64*)a.state + i * MCLB_STATE_WORDS;
        u64* myslots = (u64*)a.slots + i * a.fanout;
        u64 v, acc, nsl, dsl;
        u32 r, nreq, base, waiting;
        if (a.first) {
            v = mcl_chain_init(a.nonce, i);
            acc = 0; nsl = 0; dsl = 0; r = 0; nreq = 0; base = 0; waiting = 0;
        } else {
            v = st[0]; acc = st[1]; r = (u32)st[2]; nreq = (u32)st[3]; base = (u32)st[4]; waiting = (u32)st[5];
            nsl = st[6]; dsl = st[7];
        }
        if (waiting) {
            u64 t = 0;
            for (u32 j = lane; j < nreq; j += 32u) {
                u64 w[MCL_W];
                mcl_load_line((const u64*)a.staged, (u64)base + j, w);
                t ^= mclb_term(w, (u32)myslots[j]);
            }
            t = mclb_xor_warp(t);
            v = mcl_mix(v ^ (acc ^ t));
            r += 1u;
            waiting = 0;
            acc = 0;
        }
        while (r < (u32)a.rounds) {
            u64 fast = 0;
            u32 slowmask = 0;
            for (u32 s0 = lane; s0 < nu; s0 += 32u * SLOT_BATCH) {
                u64 w[SLOT_BATCH][MCL_W];
                bool use[SLOT_BATCH];
#pragma unroll
                for (u32 u = 0; u < SLOT_BATCH; ++u) {
                    u32 s = s0 + u * 32u;
                    use[u] = false;
                    if (s < nu) {
                        u64 ad = mcl_mix(v ^ ((u64)(s + 1) * MCL_K_ADDR)) % a.M;
                        if (mcl_mix(ad ^ a.pkey) < a.thr) {
                            slowmask |= 1u << ((s - lane) >> 5);
                        } else {
                            mcl_load_line((const u64*)a.region, ad, w[u]);
                            use[u] = true;
                        }
                    }
                }
#pragma unroll
                for (u32 u = 0; u < SLOT_BATCH; ++u)
                    if (use[u]) fast ^= mclb_term(w[u], s0 + u * 32u);
            }
            const u32 mine = (u32)__popc(slowmask);
            const u32 tot = mclb_sum_warp(mine);
            if (tot == 0u) {
                v = mcl_mix(v ^ mclb_xor_warp(fast));
                r += 1u;
                continue;
            }
            nsl += tot;
            if (lane == 0) ((volatile u64*)a.round_flags)[r] = 1ULL;
            if ((u64)tot <= a.direct_max) {
                for (u32 bits = slowmask; bits; bits &= bits - 1u) {
                    u32 s = lane + 32u * (u32)(__ffs(bits) - 1);
                    u64 ad = mcl_mix(v ^ ((u64)(s + 1) * MCL_K_ADDR)) % a.M;
                    u64 w[MCL_W];
                    mcl_load_line((const u64*)a.host_dev, ad, w);
                    fast ^= mclb_term(w, s);
                }
                v = mcl_mix(v ^ mclb_xor_warp(fast));
                r += 1u;
                dsl += tot;
                if (lane == 0) {
                    atomicAdd((unsigned long long*)&ctr[4], (unsigned long long)tot);
                    atomicAdd((unsigned long long*)&ctr[5], 1ULL);
                }
                continue;
            }
            u32 x = mine;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                u32 y = __shfl_up_sync(0xffffffffu, x, d);
                if (lane >= (u32)d) x += y;
            }
            const u32 off = x - mine;
            u64 b0 = 0;
            if (lane == 0) b0 = atomicAdd((unsigned long long*)&ctr[0], (unsigned long long)tot);
            b0 = __shfl_sync(0xffffffffu, b0, 0);
            const u64 accw = mclb_xor_warp(fast);
            if (b0 + tot > a.cap) {
                if (lane == 0) atomicExch((unsigned long long*)&ctr[6], 1ULL);
                r = (u32)a.rounds;
                break;
            }
            volatile u64* rl = (volatile u64*)a.req_lines;
            u32 k = 0;
            for (u32 bits = slowmask; bits; bits &= bits - 1u, ++k) {
                u32 s = lane + 32u * (u32)(__ffs(bits) - 1);
                u64 ad = mcl_mix(v ^ ((u64)(s + 1) * MCL_K_ADDR)) % a.M;
                rl[b0 + off + k] = ad;
                myslots[off + k] = (u64)s;
            }
            acc = accw;
            base = (u32)b0;
            nreq = tot;
            waiting = 1;
            if (lane == 0) {
                atomicAdd((unsigned long long*)&ctr[2], 1ULL);
                atomicAdd((unsigned long long*)&ctr[3], 1ULL);
            }
            break;
        }
        __syncwarp();
        if (lane == 0) {
            st[0] = v; st[1] = acc; st[2] = r; st[3] = nreq; st[4] = base; st[5] = waiting; st[6] = nsl; st[7] = dsl;
            if (!waiting) ((u64*)a.finals)[i] = v;
        }
    }
    mclb_fence_system();
    __syncwarp();
    u64 t = 0;
    if (lane == 0) t = atomicAdd((unsigned long long*)&ctr[1], 1ULL);
    t = __shfl_sync(0xffffffffu, t, 0);
    if (t == a.nwarps - 1) {
        mclb_fence();
        volatile u64* vc = (volatile u64*)ctr;
        u64 n = 0, act = 0, ovf = 0;
        if (lane == 0) {
            n = vc[0];
            act = vc[2];
            ovf = vc[6];
        }
        n = __shfl_sync(0xffffffffu, n, 0);
        act = __shfl_sync(0xffffffffu, act, 0);
        ovf = __shfl_sync(0xffffffffu, ovf, 0);
        u64 ans = 0;
        if (act == 0) {
            volatile const u64* fin = (volatile const u64*)a.finals;
            for (u64 c = lane; c < a.chains; c += 32u) ans ^= mcl_mix(fin[c] ^ ((c + 1ULL) * MCL_K_OUT));
            ans = mclb_xor_warp(ans);
        }
        if (lane == 0) {
            volatile u64* so = (volatile u64*)a.status;
            so[1] = n;
            so[2] = act;
            so[3] = ans;
            so[4] = ovf;
            vc[0] = 0;
            vc[1] = 0;
            vc[2] = 0;
            mclb_fence_system();
            so[0] = a.seq;
        }
    }
}

__device__ __forceinline__ u64 mclb_index(u64 nonce, u64 j, u64 M) {
    return mcl_mix(nonce ^ mcl_mix((j + 1ULL) * MCLB_K_IDX)) % M;
}

extern "C" __global__ void mclb_verify(const u64* dst, u64 n, u64 M, u64 nonce, u64 dkey, const u64* host,
                                       u64 sample_every, u64* out) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    u64 bad = 0, samp = 0, hbad = 0;
    for (u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x; j < n; j += stride) {
        u64 a = mclb_index(nonce, j, M);
        u64 w[MCL_W];
        mcl_load_line(dst, j, w);
        bool ok = true;
#pragma unroll
        for (int k = 0; k < MCL_W; ++k)
            ok = ok && (w[k] == mcl_mix(dkey + (a * (u64)MCL_W + (u64)k + 1ULL) * MCL_GOLDEN));
        bad += ok ? 0ULL : 1ULL;
        if (host != 0 && sample_every != 0 && j % sample_every == 0) {
            u64 h[MCL_W];
            mcl_load_line(host, a, h);
            bool same = true;
#pragma unroll
            for (int k = 0; k < MCL_W; ++k) same = same && (h[k] == w[k]);
            samp += 1ULL;
            hbad += same ? 0ULL : 1ULL;
        }
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        bad += __shfl_xor_sync(0xffffffffu, bad, m);
        samp += __shfl_xor_sync(0xffffffffu, samp, m);
        hbad += __shfl_xor_sync(0xffffffffu, hbad, m);
    }
    if ((threadIdx.x & 31u) == 0) {
        if (bad) atomicAdd((unsigned long long*)&out[0], (unsigned long long)bad);
        if (samp) atomicAdd((unsigned long long*)&out[1], (unsigned long long)samp);
        if (hbad) atomicAdd((unsigned long long*)&out[2], (unsigned long long)hbad);
    }
}

extern "C" __global__ void mclb_place(u64* region, u64 M, u64 dkey, u64 pkey, u64 thr_new, u64 thr_old, u64* out) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    u64 n = 0;
    for (u64 a = (u64)blockIdx.x * blockDim.x + threadIdx.x; a < M; a += stride) {
        u64 h = mcl_mix(a ^ pkey);
        bool now = h < thr_new, before = h < thr_old;
        if (now != before) {
            u64 g0 = a * (u64)MCL_W;
#pragma unroll
            for (int k = 0; k < MCL_W; ++k) {
                u64 wd = mcl_mix(dkey + (g0 + (u64)k + 1ULL) * MCL_GOLDEN);
                region[g0 + k] = now ? ~wd : wd;
            }
            n += 1ULL;
        }
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) n += __shfl_xor_sync(0xffffffffu, n, m);
    if ((threadIdx.x & 31u) == 0 && n) atomicAdd((unsigned long long*)&out[0], (unsigned long long)n);
}

extern "C" __global__ void mclb_check_place(const u64* region, u64 M, u64 dkey, u64 pkey, u64 thr, u64* out) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    u64 p_ok = 0, p_bad = 0, f_bad = 0;
    for (u64 a = (u64)blockIdx.x * blockDim.x + threadIdx.x; a < M; a += stride) {
        bool slow = mcl_mix(a ^ pkey) < thr;
        u64 w[MCL_W];
        mcl_load_line(region, a, w);
        bool all_poisoned = true, intact = true;
#pragma unroll
        for (int k = 0; k < MCL_W; ++k) {
            u64 wd = mcl_mix(dkey + (a * (u64)MCL_W + (u64)k + 1ULL) * MCL_GOLDEN);
            all_poisoned = all_poisoned && (w[k] == ~wd);
            intact = intact && (w[k] == wd);
        }
        if (slow) {
            p_ok += all_poisoned ? 1ULL : 0ULL;
            p_bad += all_poisoned ? 0ULL : 1ULL;
        } else {
            f_bad += intact ? 0ULL : 1ULL;
        }
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        p_ok += __shfl_xor_sync(0xffffffffu, p_ok, m);
        p_bad += __shfl_xor_sync(0xffffffffu, p_bad, m);
        f_bad += __shfl_xor_sync(0xffffffffu, f_bad, m);
    }
    if ((threadIdx.x & 31u) == 0) {
        if (p_ok) atomicAdd((unsigned long long*)&out[0], (unsigned long long)p_ok);
        if (p_bad) atomicAdd((unsigned long long*)&out[1], (unsigned long long)p_bad);
        if (f_bad) atomicAdd((unsigned long long*)&out[2], (unsigned long long)f_bad);
    }
}
