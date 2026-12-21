#pragma once
#include <atomic>
#include <cstdint>

#include "cuda_shim.h"

template <typename T>
static inline T __shfl_sync(unsigned mask, T val, int src_lane) {
    (void)mask;
    unsigned lane = threadIdx.x & 31u;
    emu_warp->slots[lane] = (unsigned long long)val;
    emu_warp->barrier();
    T r = (T)emu_warp->slots[(unsigned)src_lane & 31u];
    emu_warp->barrier();
    return r;
}

template <typename T>
static inline T __shfl_up_sync(unsigned mask, T val, int delta) {
    (void)mask;
    unsigned lane = threadIdx.x & 31u;
    emu_warp->slots[lane] = (unsigned long long)val;
    emu_warp->barrier();
    T r = lane >= (unsigned)delta ? (T)emu_warp->slots[lane - (unsigned)delta] : val;
    emu_warp->barrier();
    return r;
}

static inline void __syncwarp(unsigned mask = 0xffffffffu) {
    (void)mask;
    emu_warp->barrier();
}

static inline int __popc(unsigned x) { return __builtin_popcount(x); }
static inline int __ffs(unsigned x) { return x ? __builtin_ctz(x) + 1 : 0; }

static inline unsigned long long atomicExch(unsigned long long* p, unsigned long long v) {
    return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST);
}

static inline void mclb_fence_system(void) { std::atomic_thread_fence(std::memory_order_seq_cst); }
static inline void mclb_fence(void) { std::atomic_thread_fence(std::memory_order_seq_cst); }
