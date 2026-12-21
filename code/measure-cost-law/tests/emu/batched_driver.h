#pragma once
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <vector>

#include "../../cpu/mcl_batched.h"

struct EmuKernel {
    const char* name;
    void (*run)(unsigned gx, unsigned bx, void** params);
};

static long long emu_corrupt_at = -1;
static unsigned long long emu_corrupt_nth = 0, emu_corrupt_min = 0, emu_big_calls = 0;
static unsigned long long emu_copied = 0, emu_launches = 0, emu_htod_calls = 0, emu_dtoh_calls = 0;
static unsigned long long emu_drop_nth = 0, emu_drop_min = 0, emu_drop_calls = 0, emu_dropped_calls = 0;
static int emu_drop_all = 0, emu_drop_short = 0, emu_drop_dir = 3;
static unsigned long long emu_place_fault_nth = 0, emu_place_calls = 0;
static int emu_handle_storage[64];

static size_t emu_drop_keep(size_t n, int dir) {
    if ((!emu_drop_nth && !emu_drop_all) || n < emu_drop_min || !(emu_drop_dir & dir)) return n;
    ++emu_drop_calls;
    if (emu_drop_all || emu_drop_calls == emu_drop_nth) {
        ++emu_dropped_calls;
        return emu_drop_short ? n / 2 : 0;
    }
    return n;
}

#define EMU_U64(i) (*(const u64*)params[i])
#define EMU_U32(i) (*(const u32*)params[i])

static void emu_run_cycle(unsigned gx, unsigned bx, void** params) {
    const mclb_args a = *(const mclb_args*)params[0];
    emu_launch(gx, bx, [&] { mclb_cycle(a); });
}
static void emu_run_verify(unsigned gx, unsigned bx, void** params) {
    emu_launch(gx, bx, [&] {
        mclb_verify((const u64*)(uintptr_t)EMU_U64(0), EMU_U64(1), EMU_U64(2), EMU_U64(3), EMU_U64(4),
                    (const u64*)(uintptr_t)EMU_U64(5), EMU_U64(6), (u64*)(uintptr_t)EMU_U64(7));
    });
}
static void emu_run_place(unsigned gx, unsigned bx, void** params) {
    emu_launch(gx, bx, [&] {
        mclb_place((u64*)(uintptr_t)EMU_U64(0), EMU_U64(1), EMU_U64(2), EMU_U64(3), EMU_U64(4), EMU_U64(5),
                   (u64*)(uintptr_t)EMU_U64(6));
    });
    if (emu_place_fault_nth && ++emu_place_calls == emu_place_fault_nth) ((u64*)(uintptr_t)EMU_U64(6))[0] += 1;
}
static void emu_run_check_place(unsigned gx, unsigned bx, void** params) {
    emu_launch(gx, bx, [&] {
        mclb_check_place((const u64*)(uintptr_t)EMU_U64(0), EMU_U64(1), EMU_U64(2), EMU_U64(3), EMU_U64(4),
                         (u64*)(uintptr_t)EMU_U64(5));
    });
}
static void emu_run_fill(unsigned gx, unsigned bx, void** params) {
    emu_launch(gx, bx, [&] { mcl_fill((u64*)(uintptr_t)EMU_U64(0), EMU_U64(1), EMU_U64(2)); });
}
static void emu_run_count_slow(unsigned gx, unsigned bx, void** params) {
    emu_launch(gx, bx, [&] { mcl_count_slow(EMU_U64(0), EMU_U64(1), EMU_U64(2), (u64*)(uintptr_t)EMU_U64(3)); });
}

static EmuKernel EMU_KERNELS[] = {
    {"mclb_cycle", emu_run_cycle},       {"mclb_verify", emu_run_verify},   {"mclb_place", emu_run_place},
    {"mclb_check_place", emu_run_check_place}, {"mcl_fill", emu_run_fill}, {"mcl_count_slow", emu_run_count_slow},
};

static EmuKernel* emu_kernel(const char* name) {
    for (auto& k : EMU_KERNELS)
        if (strcmp(k.name, name) == 0) return &k;
    return nullptr;
}

enum { EMU_NOT_READY = 600, EMU_ILLEGAL_ADDRESS = 700, EMU_LAUNCH_TIMEOUT = 702, EMU_LAUNCH_FAILED = 719 };
static int emu_pending = 0, emu_sticky = 0, emu_never_idle = 0, emu_fail_stream_create = 0;
static unsigned long long emu_fail_htod_nth = 0, emu_fail_launch_nth = 0, emu_htod_seen = 0, emu_launch_seen = 0;
static std::atomic<int> emu_failed(0);
static unsigned long long emu_violations = 0;
static std::recursive_mutex emu_mu;

struct EmuRange {
    uint64_t lo, hi;
    int reads;
};
struct EmuStream;
struct EmuEvent {
    EmuStream* s = nullptr;
    uint64_t pos = 0;
};
struct EmuOp {
    int kind = 0;
    uint64_t dst = 0;
    const void* src = nullptr;
    size_t n = 0;
    void* hdst = nullptr;
    EmuKernel* k = nullptr;
    unsigned gx = 0, bx = 0;
    mclb_args args;
    EmuStream* wait_s = nullptr;
    uint64_t wait_pos = 0;
    std::vector<EmuRange> ranges;
};
struct EmuStream {
    std::deque<EmuOp> q;
    uint64_t done = 0, pushed = 0;
};
static std::vector<EmuStream*> emu_streams;

static inline void emu_violation(const char* fmt, ...) {
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    std::lock_guard<std::recursive_mutex> g(emu_mu);
    emu_violations++;
    fprintf(stderr, "OWNERSHIP VIOLATION (emulated driver): %s\n", msg);
    const char* path = getenv("FAKE_OWNERSHIP_LOG");
    if (path && *path) {
        FILE* f = fopen(path, "a");
        if (f) {
            fprintf(f, "emulated driver: %s\n", msg);
            fclose(f);
        }
    }
}

static inline unsigned long long emu_pending_in(uint64_t base, uint64_t len, int reads_only) {
    std::lock_guard<std::recursive_mutex> g(emu_mu);
    unsigned long long n = 0;
    for (EmuStream* s : emu_streams)
        for (const EmuOp& op : s->q)
            for (const EmuRange& r : op.ranges)
                if ((!reads_only || r.reads) && r.lo < base + len && base < r.hi) {
                    n++;
                    break;
                }
    return n;
}
static inline unsigned long long emu_pending_total() {
    std::lock_guard<std::recursive_mutex> g(emu_mu);
    unsigned long long n = 0;
    for (EmuStream* s : emu_streams) n += s->q.size();
    return n;
}

static void emu_exec_htod(uint64_t dst, const void* src, size_t n);
static void emu_exec_dtoh(void* dst, uint64_t src, size_t n);
static void emu_run_to(EmuStream* s, uint64_t pos) {
    std::lock_guard<std::recursive_mutex> g(emu_mu);
    while (s->done < pos && !s->q.empty()) {
        EmuOp op = s->q.front();
        s->q.pop_front();
        if (op.kind == 3) {
            emu_run_to(op.wait_s, op.wait_pos);
        } else if (op.kind == 0) {
            emu_exec_htod(op.dst, op.src, op.n);
        } else if (op.kind == 1) {
            emu_exec_dtoh(op.hdst, (uint64_t)(uintptr_t)op.src, op.n);
        } else {
            void* params[1] = {&op.args};
            op.k->run(op.gx, op.bx, params);
        }
        s->done++;
    }
}
static int emu_dead() { return emu_failed && (emu_sticky || emu_never_idle); }
static int emu_push(EmuStream* s, EmuOp op) {
    std::lock_guard<std::recursive_mutex> g(emu_mu);
    s->q.push_back(op);
    s->pushed++;
    return 0;
}

static int e_ctx_get(void** c) { *c = (void*)&emu_handle_storage[0]; return 0; }
static int e_ctx_set(void*) { return (emu_failed && emu_sticky) ? EMU_ILLEGAL_ADDRESS : 0; }
static int e_stream_create(void** s, unsigned) {
    if (emu_fail_stream_create) return EMU_ILLEGAL_ADDRESS;
    if (!emu_pending) {
        *s = (void*)&emu_handle_storage[1];
        return 0;
    }
    std::lock_guard<std::recursive_mutex> g(emu_mu);
    EmuStream* st = new EmuStream();
    emu_streams.push_back(st);
    *s = (void*)st;
    return 0;
}
static int e_ok1(void*) { return 0; }
static int e_stream_destroy(void* s) {
    if (emu_pending && s) {
        std::lock_guard<std::recursive_mutex> g(emu_mu);
        EmuStream* st = (EmuStream*)s;
        if (!st->q.empty()) emu_violation("cuStreamDestroy of a stream with %zu queued operation(s)", st->q.size());
    }
    return 0;
}
static void e_delay() {
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(2)) {
    }
}
static int e_sync(void* s) {
    e_delay();
    if (emu_pending && s) {
        if (emu_failed && emu_sticky) return EMU_ILLEGAL_ADDRESS;
        if (emu_failed && emu_never_idle) return EMU_LAUNCH_TIMEOUT;
        EmuStream* st = (EmuStream*)s;
        emu_run_to(st, st->pushed);
    }
    return 0;
}
static int e_stream_query(void* s) {
    if (!emu_pending || !s) return 0;
    if (emu_failed && emu_sticky) return EMU_ILLEGAL_ADDRESS;
    EmuStream* st = (EmuStream*)s;
    std::lock_guard<std::recursive_mutex> g(emu_mu);
    if (st->q.empty()) return 0;
    if (!(emu_failed && emu_never_idle)) emu_run_to(st, st->pushed);
    return EMU_NOT_READY;
}
static int e_wait(void* s, void* e, unsigned) {
    if (!emu_pending) return 0;
    if (emu_dead()) return EMU_ILLEGAL_ADDRESS;
    EmuEvent* ev = (EmuEvent*)e;
    if (!ev || !ev->s) return 0;
    EmuOp op;
    op.kind = 3;
    op.wait_s = ev->s;
    op.wait_pos = ev->pos;
    return emu_push((EmuStream*)s, op);
}
static int e_event_create(void** e, unsigned) {
    if (!emu_pending) {
        *e = (void*)&emu_handle_storage[2];
        return 0;
    }
    *e = (void*)new EmuEvent();
    return 0;
}
static int e_record(void* e, void* s) {
    if (!emu_pending) return 0;
    if (emu_dead()) return EMU_ILLEGAL_ADDRESS;
    std::lock_guard<std::recursive_mutex> g(emu_mu);
    EmuEvent* ev = (EmuEvent*)e;
    ev->s = (EmuStream*)s;
    ev->pos = ev->s->pushed;
    return 0;
}
static unsigned long long emu_fail_query_nth = 0, emu_query_seen = 0;
static int e_event_query(void* e) {
    if (emu_fail_query_nth && ++emu_query_seen == emu_fail_query_nth) {
        emu_failed = 1;
        return EMU_ILLEGAL_ADDRESS;
    }
    if (!emu_pending) return 0;
    if (emu_failed && emu_sticky) return EMU_ILLEGAL_ADDRESS;
    std::lock_guard<std::recursive_mutex> g(emu_mu);
    EmuEvent* ev = (EmuEvent*)e;
    if (!ev->s || ev->s->done >= ev->pos) return 0;
    if (!(emu_failed && emu_never_idle)) emu_run_to(ev->s, ev->pos);
    return EMU_NOT_READY;
}
static int e_event_sync(void* e) {
    e_delay();
    if (!emu_pending) return 0;
    if (emu_failed && emu_sticky) return EMU_ILLEGAL_ADDRESS;
    if (emu_failed && emu_never_idle) return EMU_LAUNCH_TIMEOUT;
    EmuEvent* ev = (EmuEvent*)e;
    if (ev->s) emu_run_to(ev->s, ev->pos);
    return 0;
}
static int e_elapsed(float* ms, void*, void*) { *ms = 0.001f; return 0; }
static void emu_exec_htod(uint64_t dst, const void* src, size_t n) {
    memcpy((void*)(uintptr_t)dst, src, emu_drop_keep(n, 1));
    if (emu_corrupt_at >= 0 && (unsigned long long)emu_corrupt_at >= emu_copied &&
        (unsigned long long)emu_corrupt_at < emu_copied + n)
        ((unsigned char*)(uintptr_t)dst)[emu_corrupt_at - (long long)emu_copied] ^= 0x5a;
    if (emu_corrupt_nth && n >= emu_corrupt_min && n > 0 && ++emu_big_calls == emu_corrupt_nth)
        ((unsigned char*)(uintptr_t)dst)[0] ^= 0x5a;
    emu_copied += n;
    emu_htod_calls++;
}
static void emu_exec_dtoh(void* dst, uint64_t src, size_t n) {
    memcpy(dst, (const void*)(uintptr_t)src, emu_drop_keep(n, 2));
    emu_dtoh_calls++;
}
static int e_htod(uint64_t dst, const void* src, size_t n, void* s) {
    if (emu_fail_htod_nth && ++emu_htod_seen == emu_fail_htod_nth) {
        emu_failed = 1;
        return EMU_LAUNCH_FAILED;
    }
    if (!emu_pending || !s) {
        emu_exec_htod(dst, src, n);
        return 0;
    }
    if (emu_dead()) return EMU_ILLEGAL_ADDRESS;
    if (n && emu_pending_in((uint64_t)(uintptr_t)src, n, 1))
        emu_violation("a copy is queued from host bytes [0x%llx, +%zu) that an earlier queued copy still reads (they "
                      "were written again while it was in flight)", (unsigned long long)(uintptr_t)src, n);
    EmuOp op;
    op.kind = 0;
    op.dst = dst;
    op.src = src;
    op.n = n;
    op.ranges.push_back({(uint64_t)(uintptr_t)src, (uint64_t)(uintptr_t)src + n, 1});
    op.ranges.push_back({dst, dst + n, 0});
    return emu_push((EmuStream*)s, op);
}
static int e_dtoh(void* dst, uint64_t src, size_t n, void* s) {
    if (!emu_pending || !s) {
        emu_exec_dtoh(dst, src, n);
        return 0;
    }
    if (emu_dead()) return EMU_ILLEGAL_ADDRESS;
    EmuOp op;
    op.kind = 1;
    op.hdst = dst;
    op.src = (const void*)(uintptr_t)src;
    op.n = n;
    op.ranges.push_back({src, src + n, 1});
    op.ranges.push_back({(uint64_t)(uintptr_t)dst, (uint64_t)(uintptr_t)dst + n, 0});
    return emu_push((EmuStream*)s, op);
}
static int e_launch(void* f, unsigned gx, unsigned, unsigned, unsigned bx, unsigned, unsigned, unsigned, void* s,
                    void** params, void**) {
    EmuKernel* k = (EmuKernel*)f;
    if (!k || !k->run) return 1;
    if (emu_fail_launch_nth && ++emu_launch_seen == emu_fail_launch_nth) {
        emu_failed = 1;
        return EMU_LAUNCH_FAILED;
    }
    emu_launches++;
    if (!emu_pending || !s) {
        k->run(gx, bx, params);
        return 0;
    }
    if (emu_dead()) return EMU_ILLEGAL_ADDRESS;
    EmuOp op;
    op.kind = 2;
    op.k = k;
    op.gx = gx;
    op.bx = bx;
    op.args = *(const mclb_args*)params[0];
    const mclb_args& a = op.args;
    for (uint64_t p : {a.region, a.host_dev, a.state, a.slots, a.finals, a.req_lines, a.staged, a.counters, a.status,
                       a.round_flags})
        if (p) op.ranges.push_back({p, p + 1, 1});
    return emu_push((EmuStream*)s, op);
}

static void emu_fill_api(mclb_api* a) {
    memset(a, 0, sizeof *a);
    a->ctx_get_current = e_ctx_get;
    a->ctx_set_current = e_ctx_set;
    a->stream_create = e_stream_create;
    a->stream_destroy = e_stream_destroy;
    a->stream_query = e_stream_query;
    a->stream_synchronize = e_sync;
    a->stream_wait_event = e_wait;
    a->event_create = e_event_create;
    a->event_destroy = e_ok1;
    a->event_record = e_record;
    a->event_query = e_event_query;
    a->event_synchronize = e_event_sync;
    a->event_elapsed = e_elapsed;
    a->memcpy_htod_async = e_htod;
    a->memcpy_dtoh_async = e_dtoh;
    a->launch_kernel = e_launch;
}

static inline void emu_set_pending(int on, unsigned long long fail_htod_nth, unsigned long long fail_launch_nth,
                                   int sticky, int never_idle) {
    std::lock_guard<std::recursive_mutex> g(emu_mu);
    emu_pending = on;
    emu_fail_htod_nth = fail_htod_nth;
    emu_fail_launch_nth = fail_launch_nth;
    emu_sticky = sticky;
    emu_never_idle = never_idle;
    emu_htod_seen = emu_launch_seen = emu_query_seen = 0;
    emu_failed = 0;
}
