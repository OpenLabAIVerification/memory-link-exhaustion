#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#define MCL_EMULATION 1
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static thread_local

struct dim3 { unsigned x, y, z; };

static thread_local dim3 threadIdx = {0, 0, 0};
static thread_local dim3 blockIdx = {0, 0, 0};
static dim3 blockDim = {1, 1, 1};
static dim3 gridDim = {1, 1, 1};

struct EmuWarp {
    std::mutex mu;
    std::condition_variable cv;
    unsigned arrived = 0, generation = 0;
    unsigned long long slots[32];
    void barrier() {
        std::unique_lock<std::mutex> lk(mu);
        unsigned gen = generation;
        if (++arrived == 32) {
            arrived = 0;
            ++generation;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return generation != gen; });
        }
    }
};
static thread_local EmuWarp* emu_warp = nullptr;

template <typename T>
static inline T __shfl_xor_sync(unsigned mask, T val, int lane_mask) {
    (void)mask;
    unsigned lane = threadIdx.x & 31u;
    emu_warp->slots[lane] = (unsigned long long)val;
    emu_warp->barrier();
    T r = (T)emu_warp->slots[lane ^ (unsigned)lane_mask];
    emu_warp->barrier();
    return r;
}

static inline unsigned long long atomicXor(unsigned long long* p, unsigned long long v) {
    return __atomic_fetch_xor(p, v, __ATOMIC_SEQ_CST);
}
static inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) {
    return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
}

static std::atomic<unsigned long long>* emu_clock_counter() {
    static std::atomic<unsigned long long> c{1000};
    return &c;
}
static inline unsigned long long mcl_clock(void) { return emu_clock_counter()->fetch_add(7); }
static inline unsigned long long mcl_gtimer(void) { return emu_clock_counter()->fetch_add(3); }
static inline unsigned long long mcl_clock_after(unsigned long long x, unsigned long long zero) {
    return ((x & zero) != 1ULL) ? mcl_clock() : 0ULL;
}

static inline void emu_launch(unsigned grid, unsigned block, const std::function<void()>& f) {
    gridDim = {grid, 1, 1};
    blockDim = {block, 1, 1};
    for (unsigned b = 0; b < grid; ++b) {
        for (unsigned w0 = 0; w0 < block; w0 += 32) {
            EmuWarp warp;
            std::vector<std::thread> lanes;
            for (unsigned l = 0; l < 32; ++l) {
                lanes.emplace_back([&, b, w0, l] {
                    threadIdx = {w0 + l, 0, 0};
                    blockIdx = {b, 0, 0};
                    emu_warp = &warp;
                    f();
                });
            }
            for (auto& t : lanes) t.join();
        }
    }
}
