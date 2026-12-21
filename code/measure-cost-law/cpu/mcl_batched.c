#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "mcl_batched.h"

#define MCLB_VERSION 5
#define MCLB_MAX_THREADS 1024
#define MCLB_CPU_SETSIZE 1024
#define MCLB_DRAIN_NS 60000000000ull
#define MCLB_RETIRE_NS 10000000000ull
#define MCLB_MIN_PIECE_LINES 64
#define MCLB_MAX_STREAMS 8
#define CU_SUCCESS 0
#define CU_NOT_READY 600
#define CU_STREAM_NON_BLOCKING 0x1u
#define CU_EVENT_DEFAULT 0x0u
#define CU_EVENT_DISABLE_TIMING 0x2u
#define PREFETCH_AHEAD 16u

typedef mclb_cures CUres;

static mclb_api API;
static int API_SET = 0;
static char ERR[1024];

static int fail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(ERR, sizeof ERR, fmt, ap);
    va_end(ap);
    return -1;
}

const char *mclb_error(void) { return ERR; }
int mclb_version(void) { return MCLB_VERSION; }

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
uint64_t mclb_now_ns(void) { return now_ns(); }

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

int mclb_set_api(const mclb_api *a) {
    if (!a) return fail("mclb_set_api: no table");
    API = *a;
    API_SET = 1;
    return 0;
}

static void *sym(void *h, const char *name, int *missing) {
    void *p = dlsym(h, name);
    if (!p) {
        *missing = 1;
        fail("libcuda has no symbol %s", name);
    }
    return p;
}

int mclb_load_cuda(const char *libname) {
    void *h = dlopen(libname, RTLD_NOW | RTLD_GLOBAL);
    if (!h) return fail("dlopen(%s) failed: %s", libname, dlerror());
    int miss = 0;
    mclb_api a;
    memset(&a, 0, sizeof a);
    a.ctx_get_current = (CUres(*)(void **))sym(h, "cuCtxGetCurrent", &miss);
    a.ctx_set_current = (CUres(*)(void *))sym(h, "cuCtxSetCurrent", &miss);
    a.stream_create = (CUres(*)(void **, unsigned))sym(h, "cuStreamCreate", &miss);
    a.stream_destroy = (CUres(*)(void *))sym(h, "cuStreamDestroy_v2", &miss);
    a.stream_query = (CUres(*)(void *))sym(h, "cuStreamQuery", &miss);
    a.stream_synchronize = (CUres(*)(void *))sym(h, "cuStreamSynchronize", &miss);
    a.stream_wait_event = (CUres(*)(void *, void *, unsigned))sym(h, "cuStreamWaitEvent", &miss);
    a.event_create = (CUres(*)(void **, unsigned))sym(h, "cuEventCreate", &miss);
    a.event_destroy = (CUres(*)(void *))sym(h, "cuEventDestroy_v2", &miss);
    a.event_record = (CUres(*)(void *, void *))sym(h, "cuEventRecord", &miss);
    a.event_query = (CUres(*)(void *))sym(h, "cuEventQuery", &miss);
    a.event_synchronize = (CUres(*)(void *))sym(h, "cuEventSynchronize", &miss);
    a.event_elapsed = (CUres(*)(float *, void *, void *))sym(h, "cuEventElapsedTime", &miss);
    a.memcpy_htod_async = (CUres(*)(uint64_t, const void *, size_t, void *))sym(h, "cuMemcpyHtoDAsync_v2", &miss);
    a.memcpy_dtoh_async = (CUres(*)(void *, uint64_t, size_t, void *))sym(h, "cuMemcpyDtoHAsync_v2", &miss);
    a.launch_kernel = (CUres(*)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                void *, void **, void **))sym(h, "cuLaunchKernel", &miss);
    if (miss) return -1;
    return mclb_set_api(&a);
}

#define CK(call, what)                                                       \
    do {                                                                     \
        CUres r_ = (call);                                                   \
        if (r_ != CU_SUCCESS) return fail("%s failed: CUDA error %d", what, r_); \
    } while (0)

static int stream_idle(void *s, uint64_t deadline, CUres *last) {
    uint64_t spins = 0;
    for (;;) {
        CUres q = API.stream_query(s);
        if (last) *last = q;
        if (q == CU_SUCCESS) return 0;
        if (q != CU_NOT_READY) return -1;
        if (now_ns() > deadline) return -1;
        if ((++spins & 63u) == 0) sched_yield();
        else cpu_relax();
    }
}


static inline void prefetch_line(const unsigned char *p, uint32_t b) {
    for (uint32_t o = 0; o < b; o += 64) __builtin_prefetch(p + o, 0, 0);
}

static inline void copy_line(unsigned char *d, const unsigned char *s, uint32_t b) {
    switch (b) {
    case 64: memcpy(d, s, 64); break;
    case 128: memcpy(d, s, 128); break;
    case 256: memcpy(d, s, 256); break;
    default: memcpy(d, s, b); break;
    }
}

static int gather_lines(const unsigned char *region, uint64_t M, uint32_t b, const uint64_t *idx, uint64_t n,
                        unsigned char *dst) {
    int bad = 0;
    uint64_t pre = n < PREFETCH_AHEAD ? n : PREFETCH_AHEAD;
    for (uint64_t k = 0; k < pre; k++) {
        uint64_t a = idx[k];
        if (a < M) prefetch_line(region + a * b, b);
    }
    for (uint64_t k = 0; k < n; k++) {
        if (k + PREFETCH_AHEAD < n) {
            uint64_t a2 = idx[k + PREFETCH_AHEAD];
            if (a2 < M) prefetch_line(region + a2 * b, b);
        }
        uint64_t a = idx[k];
        if (a >= M) {
            bad = 1;
            memset(dst + k * b, 0, b);
            continue;
        }
        copy_line(dst + k * b, region + a * b, b);
    }
    return bad;
}

int mclb_gather(uint64_t region, uint64_t M, uint32_t b, const uint64_t *idx, uint64_t n, uint64_t dst) {
    return gather_lines((const unsigned char *)(uintptr_t)region, M, b, idx, n, (unsigned char *)(uintptr_t)dst);
}

#define K_IDX 0x9C6E6C4E3A0F2D57ull
static inline uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
void mclb_make_indices(uint64_t *out, uint64_t n, uint64_t nonce, uint64_t M) {
    for (uint64_t j = 0; j < n; j++) out[j] = mix(nonce ^ mix((j + 1) * K_IDX)) % M;
}

struct gjob {
    int max_workers;
    int piece_mode;
    const uint64_t *idx;
    uint64_t n;
    const unsigned char *region;
    uint64_t M;
    uint32_t b;
    unsigned char *staging;
    uint64_t chunk_lines;
    uint64_t nunits;
    uint64_t R;
    _Atomic uint64_t next;
    _Atomic uint64_t limit;
    _Atomic uint32_t *done;
    _Atomic uint64_t by_workers;
    _Atomic uint64_t workers_used;
    _Atomic uint64_t max_mine;
    _Atomic int cancel;
};

static inline void unit_bounds(const struct gjob *j, uint64_t c, uint64_t *lo, uint64_t *hi) {
    if (j->piece_mode) {
        *lo = c * j->n / j->nunits;
        *hi = (c + 1) * j->n / j->nunits;
    } else {
        *lo = c * j->chunk_lines;
        *hi = *lo + j->chunk_lines;
        if (*hi > j->n) *hi = j->n;
    }
}

#ifdef MCLB_TEST_HOOKS
void (*mclb_test_hook)(int where, int who) = 0;
int mclb_test_fail_create_at = -1;
void (*mclb_test_gather_hook)(const void *dst, uint64_t bytes, int who) = 0;
uint64_t mclb_test_retire_ns = 0;
uint64_t mclb_test_drain_ns = 0;
#define MCLB_DRAIN_BOUND (mclb_test_drain_ns ? mclb_test_drain_ns : MCLB_DRAIN_NS)
#define MCLB_HOOK(where, who)                                 \
    do {                                                      \
        if (mclb_test_hook) mclb_test_hook((where), (who));   \
    } while (0)
#define MCLB_GATHER_HOOK(dst, bytes, who)                                          \
    do {                                                                           \
        if (mclb_test_gather_hook) mclb_test_gather_hook((dst), (bytes), (who));   \
    } while (0)
#define MCLB_RETIRE_BOUND (mclb_test_retire_ns ? mclb_test_retire_ns : MCLB_RETIRE_NS)
#define MCLB_CREATE(th, k, fn) \
    ((k) == mclb_test_fail_create_at ? EAGAIN : pthread_create((th), NULL, (fn), (void *)(intptr_t)(k)))
int mclb_test_fail_join_at = -1;
static int mclb_test_join(pthread_t th, int k) {
    int rc = pthread_join(th, NULL);
    return (k == mclb_test_fail_join_at && rc == 0) ? ESRCH : rc;
}
#define MCLB_JOIN(th, k) mclb_test_join((th), (k))
#else
#define MCLB_JOIN(th, k) pthread_join((th), NULL)
#define MCLB_HOOK(where, who) \
    do {                      \
    } while (0)
#define MCLB_GATHER_HOOK(dst, bytes, who) \
    do {                                  \
    } while (0)
#define MCLB_RETIRE_BOUND MCLB_RETIRE_NS
#define MCLB_DRAIN_BOUND MCLB_DRAIN_NS
#define MCLB_CREATE(th, k, fn) pthread_create((th), NULL, (fn), (void *)(intptr_t)(k))
#endif

static struct {
    pthread_t th[MCLB_MAX_THREADS];
    int cpu[MCLB_MAX_THREADS];
    int n;
    int started;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    _Atomic int session;
    _Atomic int stop;
    _Atomic int spinning;
    _Atomic uint64_t pub;
    uint64_t jobs;
    _Atomic int busy;
    _Atomic int bad;
    _Atomic int pinned;
    _Atomic int pin_failed;
    _Atomic int unsafe;
    struct gjob job;
} P = {.mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER};

static void run_job(struct gjob *j, int me) {
    uint64_t mine = 0, lo, hi;
    MCLB_HOOK(MCLB_HOOK_W_JOB_ENTER, me);
    if (j->piece_mode) {
        for (uint64_t c = (uint64_t)me; c < j->nunits; c += (uint64_t)j->max_workers) {
            if (atomic_load_explicit(&j->cancel, memory_order_acquire)) break;
            unit_bounds(j, c, &lo, &hi);
            MCLB_GATHER_HOOK(j->staging + lo * j->b, (hi - lo) * j->b, me);
            if (gather_lines(j->region, j->M, j->b, j->idx + lo, hi - lo, j->staging + lo * j->b))
                atomic_store(&P.bad, 1);
            mine += hi - lo;
            atomic_store_explicit(&j->done[c], 1u, memory_order_release);
        }
    } else {
        for (;;) {
            if (atomic_load_explicit(&j->cancel, memory_order_acquire)) break;
            uint64_t c = atomic_fetch_add(&j->next, 1);
            if (c >= j->nunits) break;
            int gave_up = 0;
            while (c >= atomic_load_explicit(&j->limit, memory_order_acquire)) {
                if (atomic_load_explicit(&j->cancel, memory_order_acquire)) {
                    gave_up = 1;
                    break;
                }
                cpu_relax();
            }
            if (gave_up) break;
            unit_bounds(j, c, &lo, &hi);
            unsigned char *dst = j->staging + (c % j->R) * j->chunk_lines * j->b;
            MCLB_GATHER_HOOK(dst, (hi - lo) * j->b, me);
            if (gather_lines(j->region, j->M, j->b, j->idx + lo, hi - lo, dst)) atomic_store(&P.bad, 1);
            mine += hi - lo;
            atomic_store_explicit(&j->done[c], 1u, memory_order_release);
        }
    }
    MCLB_HOOK(MCLB_HOOK_W_JOB_EXIT, me);
    if (mine) {
        atomic_fetch_add(&j->by_workers, mine);
        atomic_fetch_add(&j->workers_used, 1);
        uint64_t m = atomic_load(&j->max_mine);
        while (mine > m && !atomic_compare_exchange_weak(&j->max_mine, &m, mine)) {
        }
    }
}

static void *worker(void *arg) {
    int me = (int)(intptr_t)arg;
    MCLB_HOOK(MCLB_HOOK_W_START, me);
#ifdef __linux__
    if (P.cpu[me] >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(P.cpu[me], &set);
        if (pthread_setaffinity_np(pthread_self(), sizeof set, &set) == 0)
            atomic_fetch_add(&P.pinned, 1);
        else
            atomic_fetch_add(&P.pin_failed, 1);
    }
#endif
    uint64_t last = 0;
    for (;;) {
        pthread_mutex_lock(&P.mu);
        while (!atomic_load(&P.stop) && !atomic_load(&P.session)) pthread_cond_wait(&P.cv, &P.mu);
        pthread_mutex_unlock(&P.mu);
        if (atomic_load(&P.stop)) break;
        atomic_fetch_add(&P.spinning, 1);
        while (atomic_load(&P.session) && !atomic_load(&P.stop)) {
            uint64_t w = atomic_load(&P.pub);
            if (w & 1u) {
                MCLB_HOOK(MCLB_HOOK_W_OBSERVED, me);
                if ((w >> 1) != last) {
                    atomic_fetch_add(&P.busy, 1);
                    if (atomic_load(&P.pub) == w) {
                        if (me < P.job.max_workers) {
                            run_job(&P.job, me);
                            MCLB_HOOK(MCLB_HOOK_W_RAN, me);
                        }
                        last = w >> 1;
                    }
                    atomic_fetch_sub(&P.busy, 1);
                    MCLB_HOOK(MCLB_HOOK_W_DECIDED, me);
                    continue;
                }
                MCLB_HOOK(MCLB_HOOK_W_DECIDED, me);
            }
            cpu_relax();
        }
        atomic_fetch_sub(&P.spinning, 1);
    }
    MCLB_HOOK(MCLB_HOOK_W_EXIT, me);
    return NULL;
}

int mclb_pool_start(int n, const int *cpus) {
    if (P.started) return fail("the worker pool is already started");
    if (atomic_load(&P.unsafe)) return fail("the worker pool is unsafe (a failed delivery's workers did not retire): "
                                            "no new pool in this process");
    if (n < 0 || n > MCLB_MAX_THREADS) return fail("worker count %d outside [0, %d]", n, MCLB_MAX_THREADS);
    for (int k = 0; cpus && k < n; k++)
        if (cpus[k] < -1 || cpus[k] >= MCLB_CPU_SETSIZE)
            return fail("worker %d: CPU id %d cannot be represented by the affinity mask (valid: -1 or 0..%d)", k, cpus[k],
                        MCLB_CPU_SETSIZE - 1);
    atomic_store(&P.stop, 0);
    atomic_store(&P.session, 0);
    atomic_store(&P.spinning, 0);
    atomic_store(&P.pub, 0);
    P.jobs = 0;
    atomic_store(&P.busy, 0);
    atomic_store(&P.pinned, 0);
    atomic_store(&P.pin_failed, 0);
    P.n = 0;
    for (int k = 0; k < n; k++) {
        P.cpu[k] = cpus ? cpus[k] : -1;
        int rc = MCLB_CREATE(&P.th[k], k, worker);
        if (rc != 0) {
            int made = k;
            pthread_mutex_lock(&P.mu);
            atomic_store(&P.stop, 1);
            pthread_cond_broadcast(&P.cv);
            pthread_mutex_unlock(&P.mu);
            int join_failed = 0, first_join_rc = 0, first_join_k = -1;
            for (int i = 0; i < made; i++) {
                int jr = MCLB_JOIN(P.th[i], i);
                if (jr != 0) {
                    if (!join_failed) { first_join_rc = jr; first_join_k = i; }
                    join_failed++;
                }
            }
            P.n = 0;
            if (join_failed) {
                atomic_store(&P.unsafe, 1);
                return fail("pthread_create failed for worker %d of %d (error %d: %s); and %d of the %d worker(s) already "
                            "made could not be joined (first: worker %d, error %d: %s): the pool is unsafe (fail closed)",
                            k, n, rc, strerror(rc), join_failed, made, first_join_k, first_join_rc,
                            strerror(first_join_rc));
            }
            return fail("pthread_create failed for worker %d of %d (error %d: %s); the %d worker(s) already made "
                        "were stopped and joined", k, n, rc, strerror(rc), made);
        }
        P.n = k + 1;
    }
    P.started = 1;
    return 0;
}

int mclb_pool_size(void) { return P.started ? P.n : 0; }
int mclb_pool_pinned(void) { return atomic_load(&P.pinned); }
int mclb_pool_pin_failed(void) { return atomic_load(&P.pin_failed); }
int mclb_pool_spinning(void) { return atomic_load(&P.spinning); }
int mclb_pool_busy(void) { return atomic_load(&P.busy); }
int mclb_pool_unsafe(void) { return atomic_load(&P.unsafe); }

int mclb_pool_spin(int on) {
    if (!P.started || P.n == 0) return 0;
    uint64_t deadline = now_ns() + 10000000000ull;
    if (on) {
        pthread_mutex_lock(&P.mu);
        atomic_store(&P.session, 1);
        pthread_cond_broadcast(&P.cv);
        pthread_mutex_unlock(&P.mu);
        while (atomic_load(&P.spinning) < P.n) {
            if (now_ns() > deadline) return fail("the workers did not start spinning within 10 s");
            cpu_relax();
        }
    } else {
        atomic_store(&P.session, 0);
        while (atomic_load(&P.spinning) > 0) {
            if (now_ns() > deadline) return fail("the workers did not stop spinning within 10 s");
            cpu_relax();
        }
    }
    return 0;
}

int mclb_pool_stop(void) {
    if (!P.started) return 0;
    if (atomic_load(&P.unsafe))
        return fail("the worker pool is unsafe (a failed delivery's workers did not all retire): not stopped or "
                    "joined (fail closed)");
    atomic_store(&P.session, 0);
    pthread_mutex_lock(&P.mu);
    atomic_store(&P.stop, 1);
    pthread_cond_broadcast(&P.cv);
    pthread_mutex_unlock(&P.mu);
    int failed = 0, first = -1, first_rc = 0, n = P.n;
    for (int k = 0; k < n; k++) {
        int rc = MCLB_JOIN(P.th[k], k);
        if (rc != 0) {
            if (!failed) first = k, first_rc = rc;
            failed++;
        }
    }
    P.n = 0;
    P.started = 0;
    if (failed) {
        fail("release error after quiescence: pthread_join failed for %d of %d worker(s) (first: worker %d, error %d: "
             "%s); the pool was not unsafe, but those workers were not shown to have ended", failed, n, first,
             first_rc, strerror(first_rc));
        return MCLB_RELEASE_FAILED;
    }
    return 0;
}

static void job_publish(void) {
    uint64_t s = ++P.jobs;
    MCLB_HOOK(MCLB_HOOK_C_BEFORE_PUBLISH, -1);
    atomic_store(&P.pub, (s << 1) | 1u);
}

static int job_retire_within(uint64_t bound_ns) {
    MCLB_HOOK(MCLB_HOOK_C_BEFORE_RETIRE, -1);
    atomic_store(&P.pub, P.jobs << 1);
    uint64_t deadline = bound_ns ? now_ns() + bound_ns : 0;
    uint64_t spins = 0;
    while (atomic_load(&P.busy) != 0) {
        if (deadline && (++spins & 1023u) == 0 && now_ns() > deadline) {
            atomic_store(&P.unsafe, 1);
            return -1;
        }
        cpu_relax();
    }
    return 0;
}

struct mclb_ctx {
    const unsigned char *region;
    uint64_t M;
    uint32_t b;
    unsigned char *staging;
    uint64_t staging_bytes;
    uint64_t chunk_lines;
    uint64_t R;
    uint64_t min_parallel_lines;
    uint64_t min_piece_lines;
    int workers;
    int nstreams;
    void *streams[MCLB_MAX_STREAMS];
    void *join_ev[MCLB_MAX_STREAMS];
    void *kstream;
    void **slot_ev;
    void *ev0, *ev1;
    void *bulk_ev[MCLB_MAX_STREAMS];
    void *cuctx;
    uint64_t max_chunks;
    _Atomic uint32_t *done;
    uint64_t seq;
    int unsafe;
};

mclb_ctx *mclb_ctx_new(uint64_t region, uint64_t M, uint32_t b, uint64_t staging, uint64_t staging_bytes,
                       uint64_t chunk_lines, int nstreams, uint64_t max_lines, uint64_t min_parallel_lines) {
    if (!API_SET) {
        fail("no CUDA function table (mclb_load_cuda or mclb_set_api first)");
        return NULL;
    }
    if (b != 64 && b != 128 && b != 256) {
        fail("line size %u is not 64, 128 or 256", b);
        return NULL;
    }
    if (chunk_lines == 0 || chunk_lines > staging_bytes / b || max_lines > UINT64_MAX - chunk_lines) {
        fail("staging of %llu bytes holds no chunk of %llu lines of %u bytes", (unsigned long long)staging_bytes,
             (unsigned long long)chunk_lines, b);
        return NULL;
    }
    if (nstreams < 0 || nstreams > MCLB_MAX_STREAMS) {
        fail("copy streams %d outside [0, %d]", nstreams, MCLB_MAX_STREAMS);
        return NULL;
    }
    mclb_ctx *x = (mclb_ctx *)calloc(1, sizeof *x);
    if (!x) {
        fail("out of memory");
        return NULL;
    }
    x->region = (const unsigned char *)(uintptr_t)region;
    x->M = M;
    x->b = b;
    x->staging = (unsigned char *)(uintptr_t)staging;
    x->staging_bytes = staging_bytes;
    x->chunk_lines = chunk_lines;
    x->R = staging_bytes / (chunk_lines * b);
    x->min_parallel_lines = min_parallel_lines;
    x->min_piece_lines = MCLB_MIN_PIECE_LINES;
    x->workers = P.started ? P.n : 0;
    x->nstreams = nstreams;
    x->max_chunks = (max_lines + chunk_lines - 1) / chunk_lines + 1;
    if (x->max_chunks < MCLB_MAX_THREADS) x->max_chunks = MCLB_MAX_THREADS;
    x->done = (_Atomic uint32_t *)calloc(x->max_chunks, sizeof(_Atomic uint32_t));
    x->slot_ev = (void **)calloc(x->R, sizeof(void *));
    if (!x->done || !x->slot_ev) {
        fail("out of memory");
        mclb_ctx_free(x);
        return NULL;
    }
    if (API.ctx_get_current(&x->cuctx) != CU_SUCCESS || !x->cuctx) {
        fail("no current CUDA context in the calling thread");
        mclb_ctx_free(x);
        return NULL;
    }
    if (API.stream_create(&x->kstream, CU_STREAM_NON_BLOCKING) != CU_SUCCESS) {
        fail("cuStreamCreate failed (kernel stream)");
        mclb_ctx_free(x);
        return NULL;
    }
    for (int k = 0; k < nstreams; k++) {
        if (API.stream_create(&x->streams[k], CU_STREAM_NON_BLOCKING) != CU_SUCCESS ||
            API.event_create(&x->join_ev[k], CU_EVENT_DISABLE_TIMING) != CU_SUCCESS) {
            fail("cuStreamCreate/cuEventCreate failed (copy stream %d)", k);
            mclb_ctx_free(x);
            return NULL;
        }
    }
    for (int k = 0; k < MCLB_MAX_STREAMS; k++) {
        if (API.event_create(&x->bulk_ev[k], CU_EVENT_DISABLE_TIMING) != CU_SUCCESS) {
            fail("cuEventCreate failed (bulk)");
            mclb_ctx_free(x);
            return NULL;
        }
    }
    for (uint64_t s = 0; s < x->R; s++) {
        if (API.event_create(&x->slot_ev[s], CU_EVENT_DISABLE_TIMING) != CU_SUCCESS) {
            fail("cuEventCreate failed (staging slot %llu)", (unsigned long long)s);
            mclb_ctx_free(x);
            return NULL;
        }
    }
    if (API.event_create(&x->ev0, CU_EVENT_DEFAULT) != CU_SUCCESS ||
        API.event_create(&x->ev1, CU_EVENT_DEFAULT) != CU_SUCCESS) {
        fail("cuEventCreate failed (timing)");
        mclb_ctx_free(x);
        return NULL;
    }
    return x;
}

uint64_t mclb_ctx_slots(const mclb_ctx *x) { return x ? x->R : 0; }

int mclb_ctx_set_workers(mclb_ctx *x, int n) {
    if (n < 0 || n > (P.started ? P.n : 0)) return fail("%d workers requested, the pool has %d", n, P.started ? P.n : 0);
    x->workers = n;
    return 0;
}

int mclb_ctx_set_min_piece_lines(mclb_ctx *x, uint64_t m) {
    if (!x) return fail("no context");
    x->min_piece_lines = m;
    return 0;
}
uint64_t mclb_ctx_kstream(const mclb_ctx *x) { return x ? (uint64_t)(uintptr_t)x->kstream : 0; }

int mclb_ctx_sync(mclb_ctx *x) {
    CUres r = API.ctx_set_current(x->cuctx);
    if (r != CU_SUCCESS) {
        x->unsafe = 1;
        fail("cuCtxSetCurrent failed: CUDA error %d", r);
        return MCLB_UNSAFE;
    }
    if ((r = API.stream_synchronize(x->kstream)) != CU_SUCCESS) {
        x->unsafe = 1;
        fail("cuStreamSynchronize (kernel stream) failed: CUDA error %d", r);
        return MCLB_UNSAFE;
    }
    for (int k = 0; k < x->nstreams; k++)
        if ((r = API.stream_synchronize(x->streams[k])) != CU_SUCCESS) {
            x->unsafe = 1;
            fail("cuStreamSynchronize (copy stream %d) failed: CUDA error %d", k, r);
            return MCLB_UNSAFE;
        }
    return 0;
}

static int ctx_drain(mclb_ctx *x, uint64_t bound_ns, char *why, size_t why_n) {
    uint64_t deadline = now_ns() + (bound_ns ? bound_ns : MCLB_DRAIN_BOUND);
    int bad = 0;
    size_t used = 0;
    why[0] = 0;
    if (x->unsafe) {
        snprintf(why, why_n, "the context was marked unsafe earlier");
        return -1;
    }
    CUres r = API.ctx_set_current(x->cuctx);
    if (r != CU_SUCCESS) {
        used += (size_t)snprintf(why + used, why_n - used, "cuCtxSetCurrent: CUDA error %d", r);
        bad = 1;
    }
    for (int k = -1; !bad && k < x->nstreams; k++) {
        void *s = k < 0 ? x->kstream : x->streams[k];
        if (!s) continue;
        CUres last = CU_SUCCESS;
        if (stream_idle(s, deadline, &last)) {
            bad = 1;
            if (used < why_n)
                used += (size_t)snprintf(why + used, why_n - used, "%s%s not shown idle (cuStreamQuery: CUDA %s %d)",
                                         used ? "; " : "", k < 0 ? "the kernel stream" : "a copy stream",
                                         last == CU_NOT_READY ? "still not ready at the bound:" : "error", last);
        }
    }
    if (bad) x->unsafe = 1;
    return bad ? -1 : 0;
}

int mclb_ctx_quiesce(mclb_ctx *x, uint64_t bound_ns) {
    if (!x) return fail("no context");
    char why[600];
    if (ctx_drain(x, bound_ns, why, sizeof why))
        return fail("quiescence not established: %s (fail closed: nothing this context may use may be freed, reused "
                    "or overwritten)", why);
    return 0;
}

int mclb_ctx_unsafe(const mclb_ctx *x) { return x ? x->unsafe : 0; }

struct release_log {
    int calls, failed;
    size_t used;
    char why[700];
};

static void release_result(struct release_log *L, CUres r, const char *op, const char *which, long long k) {
    L->calls++;
    if (r == CU_SUCCESS) return;
    L->failed++;
    if (L->failed <= 4 && L->used < sizeof L->why) {
        int n = snprintf(L->why + L->used, sizeof L->why - L->used, "%s%s (%s %lld): CUDA error %d",
                         L->used ? "; " : "", op, which, k, (int)r);
        if (n > 0) L->used += (size_t)n;
    } else if (L->failed == 5 && L->used < sizeof L->why) {
        int n = snprintf(L->why + L->used, sizeof L->why - L->used, "; ...");
        if (n > 0) L->used += (size_t)n;
    }
}

int mclb_ctx_free(mclb_ctx *x) {
    if (!x) return 0;
    struct release_log L;
    memset(&L, 0, sizeof L);
    if (API_SET && x->cuctx) {
        char why[600];
        if (x->unsafe || ctx_drain(x, 0, why, sizeof why))
            return fail("the context was not freed (fail closed): %s", x->unsafe ? "it is unsafe" : why);
        for (int k = 0; k < x->nstreams; k++) {
            if (x->join_ev[k]) release_result(&L, API.event_destroy(x->join_ev[k]), "cuEventDestroy", "join event", k);
            if (x->streams[k]) release_result(&L, API.stream_destroy(x->streams[k]), "cuStreamDestroy", "copy stream", k);
        }
        for (int k = 0; k < MCLB_MAX_STREAMS; k++)
            if (x->bulk_ev[k]) release_result(&L, API.event_destroy(x->bulk_ev[k]), "cuEventDestroy", "bulk event", k);
        if (x->slot_ev)
            for (uint64_t s = 0; s < x->R; s++)
                if (x->slot_ev[s])
                    release_result(&L, API.event_destroy(x->slot_ev[s]), "cuEventDestroy", "staging slot event",
                                   (long long)s);
        if (x->ev0) release_result(&L, API.event_destroy(x->ev0), "cuEventDestroy", "timing event", 0);
        if (x->ev1) release_result(&L, API.event_destroy(x->ev1), "cuEventDestroy", "timing event", 1);
        if (x->kstream) release_result(&L, API.stream_destroy(x->kstream), "cuStreamDestroy", "kernel stream", 0);
    }
    free((void *)x->done);
    free(x->slot_ev);
    free(x);
    if (L.failed) {
        fail("release error after quiescence: %d of %d destroy call(s) of the C context failed: %s (the context was "
             "idle; it is partially released, the rest is left to the driver's teardown at process exit)",
             L.failed, L.calls, L.why);
        return MCLB_RELEASE_FAILED;
    }
    return 0;
}

static int fail_drained(mclb_ctx *x) {
    char why[600];
    if (ctx_drain(x, 0, why, sizeof why) == 0) return -1;
    size_t L = strlen(ERR);
    if (L < sizeof ERR)
        snprintf(ERR + L, sizeof ERR - L, "; and quiescence was not established: %s (fail closed: nothing this "
                 "context may use may be freed, reused or overwritten)", why);
    return MCLB_UNSAFE;
}

static int invalid(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(ERR, sizeof ERR, fmt, ap);
    va_end(ap);
    return MCLB_INVALID;
}

static int refuse_unsafe(const char *what) {
    fail("this context is unsafe (earlier device work was not shown finished): %s", what);
    return MCLB_UNSAFE;
}

#define CKD(x, call, what)                                                   \
    do {                                                                     \
        CUres r_ = (call);                                                   \
        if (r_ != CU_SUCCESS) {                                              \
            fail("%s failed: CUDA error %d", what, r_);                      \
            return fail_drained(x);                                          \
        }                                                                    \
    } while (0)

static void *copy_stream(mclb_ctx *x, uint64_t k) {
    return x->nstreams == 0 ? x->kstream : x->streams[k % (uint64_t)x->nstreams];
}

int mclb_deliver(mclb_ctx *x, const uint64_t *idx, uint64_t n, uint64_t dst, int wait, mclb_dstats *st,
                 uint64_t timeout_ns) {
    mclb_dstats s0;
    memset(&s0, 0, sizeof s0);
    mclb_dstats *s = st ? st : &s0;
    memset(s, 0, sizeof *s);
    s->t_start = now_ns();
    if (x->unsafe) return refuse_unsafe("no delivery");
    if (x->b == 0 || n > UINT64_MAX / x->b)
        return invalid("%llu lines of %u bytes overflow a byte count", (unsigned long long)n, (unsigned)x->b);
    uint64_t deadline = s->t_start + (timeout_ns ? timeout_ns : 60000000000ull);
    s->lines = n;
    s->bytes = n * x->b;
    if (n == 0) {
        s->t_gathered = s->t_issued = s->t_done = now_ns();
        return 0;
    }
    if (x->unsafe) return refuse_unsafe("no delivery");
    if (atomic_load(&P.unsafe)) {
        x->unsafe = 1;
        return refuse_unsafe("no delivery (the worker pool is unsafe: a failed delivery's workers did not retire)");
    }
    CKD(x, API.ctx_set_current(x->cuctx), "cuCtxSetCurrent");
    const uint64_t CL = x->chunk_lines, R = x->R, b = x->b;
    const uint64_t nchunks = (n + CL - 1) / CL;
    if (nchunks > x->max_chunks) {
        fail("%llu lines exceed this context's planned maximum", (unsigned long long)n);
        return fail_drained(x);
    }
    const int wrap = nchunks > R;
    s->chunks = nchunks;
    s->ring_wraps = wrap ? (nchunks - 1) / R : 0;
    int used[MCLB_MAX_STREAMS] = {0};
    const int nw = x->workers < (P.started ? P.n : 0) ? x->workers : (P.started ? P.n : 0);
    s->workers_allowed = (uint64_t)nw;
    int workers = nw > 0 && n >= x->min_parallel_lines;
    int piece = 0;
    uint64_t nunits = nchunks;
    if (workers) {
        if (x->min_piece_lines > 0 && n <= (uint64_t)nw * CL && !wrap) {
            uint64_t np = (n + x->min_piece_lines - 1) / x->min_piece_lines;
            if (np > (uint64_t)nw) np = (uint64_t)nw;
            if (np >= 2) {
                piece = 1;
                nunits = np;
            } else {
                workers = 0;
            }
        } else if (nchunks < 2) {
            workers = 0;
        }
    }
    if (nunits > x->max_chunks) {
        fail("%llu units exceed this context's planned maximum", (unsigned long long)nunits);
        return fail_drained(x);
    }
    if (!workers) {
        if (!wrap) {
            MCLB_GATHER_HOOK(x->staging, n * b, -1);
            if (gather_lines(x->region, x->M, x->b, idx, n, x->staging)) {
                fail("a line index is outside the region (M = %llu)", (unsigned long long)x->M);
                return fail_drained(x);
            }
            s->t_gathered = now_ns();
            void *cs = copy_stream(x, 0);
            CKD(x, API.memcpy_htod_async(dst, x->staging, (size_t)(n * b), cs), "cuMemcpyHtoDAsync");
            used[0] = 1;
            s->copies = 1;
        } else {
            for (uint64_t c = 0; c < nchunks; c++) {
                uint64_t lo = c * CL, hi = lo + CL < n ? lo + CL : n;
                void *ev = x->slot_ev[c % R];
                if (c >= R) CKD(x, API.event_synchronize(ev), "cuEventSynchronize (staging slot)");
                unsigned char *slot = x->staging + (c % R) * CL * b;
                MCLB_GATHER_HOOK(slot, (hi - lo) * b, -1);
                if (gather_lines(x->region, x->M, x->b, idx + lo, hi - lo, slot)) {
                    fail("a line index is outside the region (M = %llu)", (unsigned long long)x->M);
                    return fail_drained(x);
                }
                void *cs = copy_stream(x, s->copies);
                if (x->nstreams) used[s->copies % (uint64_t)x->nstreams] = 1;
                CKD(x, API.memcpy_htod_async(dst + lo * b, slot, (size_t)((hi - lo) * b), cs), "cuMemcpyHtoDAsync");
                CKD(x, API.event_record(ev, cs), "cuEventRecord (staging slot)");
                s->copies++;
            }
            s->t_gathered = now_ns();
        }
        s->by_caller = n;
    } else {
        if (!atomic_load(&P.session)) {
            s->session_begun_inside = 1;
            if (mclb_pool_spin(1)) return fail_drained(x);
        }
        struct gjob *j = &P.job;
        j->max_workers = nw;
        j->piece_mode = piece;
        atomic_store(&j->cancel, 0);
        for (uint64_t c = 0; c < nunits; c++) atomic_store_explicit(&x->done[c], 0u, memory_order_relaxed);
        j->idx = idx;
        j->n = n;
        j->region = x->region;
        j->M = x->M;
        j->b = x->b;
        j->staging = x->staging;
        j->chunk_lines = CL;
        j->nunits = nunits;
        j->R = R;
        j->done = x->done;
        atomic_store(&j->next, 0);
        atomic_store(&j->limit, wrap ? R : nunits);
        atomic_store(&j->by_workers, 0);
        atomic_store(&j->workers_used, 0);
        atomic_store(&j->max_mine, 0);
        atomic_store(&P.bad, 0);
        job_publish();
        uint64_t next_copy = 0, completed = 0;
        int err = 0;
        while (next_copy < nunits) {
            if (wrap) {
                while (completed < next_copy) {
                    CUres q = API.event_query(x->slot_ev[completed % R]);
                    if (q == CU_SUCCESS) {
                        completed++;
                        atomic_store_explicit(&j->limit, completed + R, memory_order_release);
                    } else if (q == CU_NOT_READY) {
                        break;
                    } else {
                        err = fail("cuEventQuery (staging slot) failed: CUDA error %d", q);
                        break;
                    }
                }
                if (err) break;
            }
            if (atomic_load_explicit(&x->done[next_copy], memory_order_acquire)) {
                uint64_t e = next_copy + 1;
                if (!wrap)
                    while (e < nunits && atomic_load_explicit(&x->done[e], memory_order_acquire)) e++;
                uint64_t lo, hi, lo2, hi2;
                unit_bounds(j, next_copy, &lo, &hi);
                unit_bounds(j, e - 1, &lo2, &hi2);
                const unsigned char *src = wrap ? x->staging + (next_copy % R) * CL * b : x->staging + lo * b;
                void *cs = copy_stream(x, s->copies);
                if (x->nstreams) used[s->copies % (uint64_t)x->nstreams] = 1;
                CUres r1 = API.memcpy_htod_async(dst + lo * b, src, (size_t)((hi2 - lo) * b), cs);
                if (r1 != CU_SUCCESS) {
                    err = fail("cuMemcpyHtoDAsync failed: CUDA error %d", r1);
                    break;
                }
                if (wrap) {
                    CUres r2 = API.event_record(x->slot_ev[next_copy % R], cs);
                    if (r2 != CU_SUCCESS) {
                        err = fail("cuEventRecord (staging slot) failed: CUDA error %d", r2);
                        break;
                    }
                }
                s->copies++;
                next_copy = e;
            } else {
                if (now_ns() > deadline) {
                    err = fail("delivery timed out (%s %llu of %llu not gathered)", piece ? "piece" : "chunk",
                               (unsigned long long)next_copy, (unsigned long long)nunits);
                    break;
                }
                cpu_relax();
            }
        }
        s->t_gathered = now_ns();
        if (err) {
            atomic_store_explicit(&j->cancel, 1, memory_order_release);
            if (job_retire_within(MCLB_RETIRE_BOUND)) {
                x->unsafe = 1;
                size_t L = strlen(ERR);
                if (L < sizeof ERR)
                    snprintf(ERR + L, sizeof ERR - L, "; and %d worker(s) did not retire within the bound (fail closed: "
                             "the staging and the request list may still be written)", atomic_load(&P.busy));
                return MCLB_UNSAFE;
            }
            if (s->session_begun_inside) mclb_pool_spin(0);
            return fail_drained(x);
        }
        job_retire_within(0);
        s->by_workers = atomic_load(&j->by_workers);
        s->workers_used = atomic_load(&j->workers_used);
        s->max_worker_lines = atomic_load(&j->max_mine);
        s->pieces = piece ? nunits : 0;
        if (s->session_begun_inside) mclb_pool_spin(0);
        if (atomic_load(&P.bad)) {
            fail("a line index is outside the region (M = %llu)", (unsigned long long)x->M);
            return fail_drained(x);
        }
    }
    s->t_issued = now_ns();
    if (wait) {
        if (x->nstreams == 0) {
            CKD(x, API.stream_synchronize(x->kstream), "cuStreamSynchronize");
        } else {
            for (int k = 0; k < x->nstreams; k++)
                if (used[k]) CKD(x, API.stream_synchronize(x->streams[k]), "cuStreamSynchronize");
        }
    } else if (x->nstreams > 0) {
        for (int k = 0; k < x->nstreams; k++) {
            if (!used[k]) continue;
            CKD(x, API.event_record(x->join_ev[k], x->streams[k]), "cuEventRecord (join)");
            CKD(x, API.stream_wait_event(x->kstream, x->join_ev[k], 0), "cuStreamWaitEvent");
        }
    }
    s->t_done = now_ns();
    return 0;
}

int mclb_copy_htod(mclb_ctx *x, uint64_t dst, uint64_t src, uint64_t n) {
    if (x->unsafe) return refuse_unsafe("no copy");
    CKD(x, API.ctx_set_current(x->cuctx), "cuCtxSetCurrent");
    CKD(x, API.memcpy_htod_async(dst, (const void *)(uintptr_t)src, (size_t)n, x->kstream), "cuMemcpyHtoDAsync");
    CKD(x, API.stream_synchronize(x->kstream), "cuStreamSynchronize");
    return 0;
}

int mclb_copy_dtoh(mclb_ctx *x, uint64_t dst, uint64_t src, uint64_t n) {
    if (x->unsafe) return refuse_unsafe("no copy");
    CKD(x, API.ctx_set_current(x->cuctx), "cuCtxSetCurrent");
    CKD(x, API.memcpy_dtoh_async((void *)(uintptr_t)dst, src, (size_t)n, x->kstream), "cuMemcpyDtoHAsync");
    CKD(x, API.stream_synchronize(x->kstream), "cuStreamSynchronize");
    return 0;
}

int mclb_bulk(mclb_ctx *x, uint64_t dev, uint64_t host, uint64_t bytes, int dir, int nstreams, mclb_bulk_res *r) {
    if (x->unsafe) return refuse_unsafe("no bulk copy");
    if (!r) return invalid("bulk: no result block");
    if (nstreams < 1 || nstreams > x->nstreams)
        return invalid("bulk: %d streams, this context has %d", nstreams, x->nstreams);
    if (dir != 0 && dir != 1) return invalid("bulk: direction %d is neither 0 (host to device) nor 1 (device to host)", dir);
    if (bytes == 0 || (bytes & 4095ull) != 0)
        return invalid("bulk: %llu bytes is not a positive multiple of 4 KiB", (unsigned long long)bytes);
    CKD(x, API.ctx_set_current(x->cuctx), "cuCtxSetCurrent");
    uint64_t part = ((bytes / (uint64_t)nstreams) + 4095) & ~4095ull;
    void *s0 = x->streams[0];
    uint64_t t0 = now_ns();
    CKD(x, API.event_record(x->ev0, s0), "cuEventRecord");
    for (int k = 1; k < nstreams; k++) CKD(x, API.stream_wait_event(x->streams[k], x->ev0, 0), "cuStreamWaitEvent");
    uint64_t off = 0;
    int parts = 0;
    for (int k = 0; k < nstreams && off < bytes; k++) {
        uint64_t len = bytes - off < part ? bytes - off : part;
        if (dir == 0)
            CKD(x, API.memcpy_htod_async(dev + off, (const void *)(uintptr_t)(host + off), (size_t)len, x->streams[k]),
                "cuMemcpyHtoDAsync");
        else
            CKD(x, API.memcpy_dtoh_async((void *)(uintptr_t)(host + off), dev + off, (size_t)len, x->streams[k]),
                "cuMemcpyDtoHAsync");
        off += len;
        parts++;
    }
    if (off != bytes) {
        fail("bulk: the %d part(s) cover %llu of %llu bytes", parts, (unsigned long long)off, (unsigned long long)bytes);
        return fail_drained(x);
    }
    for (int k = 1; k < parts; k++) {
        CKD(x, API.event_record(x->bulk_ev[k], x->streams[k]), "cuEventRecord");
        CKD(x, API.stream_wait_event(s0, x->bulk_ev[k], 0), "cuStreamWaitEvent");
    }
    CKD(x, API.event_record(x->ev1, s0), "cuEventRecord");
    CKD(x, API.event_synchronize(x->ev1), "cuEventSynchronize");
    uint64_t t1 = now_ns();
    float ms = 0;
    CKD(x, API.event_elapsed(&ms, x->ev0, x->ev1), "cuEventElapsedTime");
    r->event_ms = ms;
    r->host_ns = t1 - t0;
    r->parts = (uint64_t)parts;
    return 0;
}

typedef struct mclb_args {
    uint64_t region, host_dev, M, nonce, pkey, thr;
    uint64_t chains, rounds, fanout, nwarps;
    uint64_t state, slots, finals, req_lines;
    uint64_t staged, counters, status, round_flags;
    uint64_t seq, first, direct_max, cap, pad0, pad1;
} mclb_args;

static int wait_status(mclb_ctx *x, volatile uint64_t *st, uint64_t seq, uint64_t deadline) {
    uint64_t spins = 0;
    for (;;) {
        if (st[0] == seq) {
            atomic_thread_fence(memory_order_acquire);
            return 0;
        }
        if ((++spins & 1023u) == 0) {
            CUres q = API.stream_query(x->kstream);
            if (q == CU_SUCCESS) {
                atomic_thread_fence(memory_order_seq_cst);
                if (st[0] == seq) {
                    atomic_thread_fence(memory_order_acquire);
                    return 0;
                }
                return fail("the cycle kernel (sequence %llu) ended without writing its status",
                            (unsigned long long)seq);
            }
            if (q != CU_NOT_READY) return fail("the cycle kernel failed: CUDA error %d (cuStreamQuery)", q);
            if (now_ns() > deadline) return fail("timed out waiting for cycle %llu", (unsigned long long)seq);
        }
        cpu_relax();
    }
}

int mclb_cheat(mclb_ctx *x, const mclb_cheat_cfg *c, mclb_cheat_res *r) {
    memset(r, 0, sizeof *r);
    r->t_start = now_ns();
    r->workers_allowed = (uint64_t)(x->workers < (P.started ? P.n : 0) ? x->workers : (P.started ? P.n : 0));
    uint64_t deadline = r->t_start + (c->timeout_ns ? c->timeout_ns : 30000000000ull);
    if (x->unsafe) return refuse_unsafe("no cycle");
    if (x->b == 0 || c->cap > x->staging_bytes / x->b)
        return invalid("staging (%llu bytes) smaller than one cycle's capacity (%llu lines)",
                       (unsigned long long)x->staging_bytes, (unsigned long long)c->cap);
    CKD(x, API.ctx_set_current(x->cuctx), "cuCtxSetCurrent");
    if (P.started && P.n > 0 && !atomic_load(&P.session)) {
        r->session_begun_inside = 1;
        if (mclb_pool_spin(1)) return fail_drained(x);
    }
    mclb_args a;
    memset(&a, 0, sizeof a);
    a.region = c->region;
    a.host_dev = c->host_dev;
    a.M = c->M;
    a.nonce = c->nonce;
    a.pkey = c->pkey;
    a.thr = c->thr;
    a.chains = c->chains;
    a.rounds = c->rounds;
    a.fanout = c->fanout;
    a.nwarps = c->grid * (c->block / 32);
    a.state = c->state;
    a.slots = c->slots;
    a.finals = c->finals;
    a.req_lines = c->req_lines_dev;
    a.staged = c->staged;
    a.counters = c->counters;
    a.status = c->status_dev;
    a.round_flags = c->round_flags;
    a.first = 1;
    a.direct_max = c->direct_max;
    a.cap = c->cap;
    volatile uint64_t *st = (volatile uint64_t *)(uintptr_t)c->status_host;
    int rc = 0;
    for (;;) {
        a.seq = ++x->seq;
        void *params[1] = {&a};
        uint64_t t = now_ns();
        CUres lr = API.launch_kernel((void *)(uintptr_t)c->cycle_fn, (unsigned)c->grid, 1, 1, (unsigned)c->block, 1,
                                     1, 0, x->kstream, params, NULL);
        r->ns_launch += now_ns() - t;
        if (lr != CU_SUCCESS) {
            rc = fail("cuLaunchKernel (cycle %llu) failed: CUDA error %d", (unsigned long long)r->cycles, lr);
            break;
        }
        a.first = 0;
        r->cycles++;
        t = now_ns();
        if (wait_status(x, st, a.seq, deadline)) {
            rc = -1;
            break;
        }
        r->ns_wait_gpu += now_ns() - t;
        uint64_t n = st[1], act = st[2], ovf = st[4];
        if (ovf) {
            rc = fail("cycle %llu: more requests than the capacity %llu", (unsigned long long)r->cycles,
                      (unsigned long long)c->cap);
            break;
        }
        if (act == 0) {
            r->answer = st[3];
            break;
        }
        if (n == 0 || n > c->cap) {
            rc = fail("cycle %llu: %llu chains wait for %llu lines (capacity %llu)", (unsigned long long)r->cycles,
                      (unsigned long long)act, (unsigned long long)n, (unsigned long long)c->cap);
            break;
        }
        if (r->cycles > c->rounds + 1) {
            rc = fail("more cycles (%llu) than rounds + 1: the chains do not advance", (unsigned long long)r->cycles);
            break;
        }
        mclb_dstats ds;
        t = now_ns();
        int dr = mclb_deliver(x, (const uint64_t *)(uintptr_t)c->req_lines_host, n, c->staged, 0, &ds,
                              deadline > now_ns() ? deadline - now_ns() : 1);
        if (dr) {
            rc = dr;
            break;
        }
        r->ns_deliver += now_ns() - t;
        r->deliveries++;
        r->workers_allowed = ds.workers_allowed;
        if (ds.workers_used) r->worker_deliveries++;
        r->workers_used_sum += ds.workers_used;
        if (ds.workers_used > r->workers_used_max) r->workers_used_max = ds.workers_used;
        if (ds.pieces) r->piece_deliveries++;
        r->requests += n;
        r->copies += ds.copies;
        if (n > r->max_requests) r->max_requests = n;
    }
    if (rc == -1 && !x->unsafe) {
        char why[600];
        if (ctx_drain(x, 0, why, sizeof why)) {
            size_t L = strlen(ERR);
            if (L < sizeof ERR)
                snprintf(ERR + L, sizeof ERR - L, "; and quiescence was not established: %s (fail closed)", why);
            rc = MCLB_UNSAFE;
        }
    } else if (rc == -1) {
        rc = MCLB_UNSAFE;
    }
    r->t_end = now_ns();
    r->bytes = r->requests * x->b;
    if (r->session_begun_inside && !atomic_load(&P.unsafe)) mclb_pool_spin(0);
    return rc;
}
