#ifndef MCL_BATCHED_H
#define MCL_BATCHED_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef int mclb_cures;

typedef struct mclb_api {
    mclb_cures (*ctx_get_current)(void **ctx);
    mclb_cures (*ctx_set_current)(void *ctx);
    mclb_cures (*stream_create)(void **s, unsigned flags);
    mclb_cures (*stream_destroy)(void *s);
    mclb_cures (*stream_query)(void *s);
    mclb_cures (*stream_synchronize)(void *s);
    mclb_cures (*stream_wait_event)(void *s, void *e, unsigned flags);
    mclb_cures (*event_create)(void **e, unsigned flags);
    mclb_cures (*event_destroy)(void *e);
    mclb_cures (*event_record)(void *e, void *s);
    mclb_cures (*event_query)(void *e);
    mclb_cures (*event_synchronize)(void *e);
    mclb_cures (*event_elapsed)(float *ms, void *e0, void *e1);
    mclb_cures (*memcpy_htod_async)(uint64_t dst, const void *src, size_t n, void *s);
    mclb_cures (*memcpy_dtoh_async)(void *dst, uint64_t src, size_t n, void *s);
    mclb_cures (*launch_kernel)(void *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                                unsigned bz, unsigned shmem, void *s, void **params, void **extra);
} mclb_api;

typedef struct mclb_dstats {
    uint64_t lines, bytes, chunks, copies, workers_used, by_workers, by_caller, ring_wraps;
    uint64_t t_start, t_gathered, t_issued, t_done;
    uint64_t session_begun_inside;
    uint64_t workers_allowed, pieces, max_worker_lines;
} mclb_dstats;

typedef struct mclb_bulk_res {
    double event_ms;
    uint64_t host_ns;
    uint64_t parts;
} mclb_bulk_res;

typedef struct mclb_cheat_cfg {
    uint64_t cycle_fn, grid, block;
    uint64_t region, host_dev, M, nonce, pkey, thr;
    uint64_t chains, rounds, fanout;
    uint64_t state, slots, finals, req_lines_dev, req_lines_host;
    uint64_t staged, counters, status_dev, status_host, round_flags;
    uint64_t direct_max, cap, timeout_ns;
} mclb_cheat_cfg;

typedef struct mclb_cheat_res {
    uint64_t answer, cycles, deliveries, requests, max_requests, bytes, copies;
    uint64_t t_start, t_end, ns_wait_gpu, ns_deliver, ns_launch;
    uint64_t session_begun_inside, worker_deliveries;
    uint64_t workers_allowed, workers_used_max, workers_used_sum, piece_deliveries;
} mclb_cheat_res;

typedef struct mclb_ctx mclb_ctx;

const char *mclb_error(void);
int mclb_version(void);
uint64_t mclb_now_ns(void);
int mclb_set_api(const mclb_api *a);
int mclb_load_cuda(const char *libname);
int mclb_gather(uint64_t region, uint64_t M, uint32_t b, const uint64_t *idx, uint64_t n, uint64_t dst);
void mclb_make_indices(uint64_t *out, uint64_t n, uint64_t nonce, uint64_t M);
int mclb_pool_start(int n, const int *cpus);
int mclb_pool_size(void);
int mclb_pool_pinned(void);
int mclb_pool_pin_failed(void);
int mclb_pool_spinning(void);
int mclb_pool_spin(int on);
#define MCLB_UNSAFE (-2)
#define MCLB_RELEASE_FAILED (-3)
#define MCLB_INVALID (-4)
int mclb_pool_stop(void);
int mclb_pool_busy(void);
int mclb_pool_unsafe(void);
mclb_ctx *mclb_ctx_new(uint64_t region, uint64_t M, uint32_t b, uint64_t staging, uint64_t staging_bytes,
                       uint64_t chunk_lines, int nstreams, uint64_t max_lines, uint64_t min_parallel_lines);
uint64_t mclb_ctx_slots(const mclb_ctx *x);
int mclb_ctx_set_workers(mclb_ctx *x, int n);
int mclb_ctx_set_min_piece_lines(mclb_ctx *x, uint64_t m);
int mclb_ctx_sync(mclb_ctx *x);
int mclb_ctx_quiesce(mclb_ctx *x, uint64_t bound_ns);
int mclb_ctx_unsafe(const mclb_ctx *x);
int mclb_ctx_free(mclb_ctx *x);
int mclb_deliver(mclb_ctx *x, const uint64_t *idx, uint64_t n, uint64_t dst, int wait, mclb_dstats *st,
                 uint64_t timeout_ns);
int mclb_copy_dtoh(mclb_ctx *x, uint64_t dst, uint64_t src, uint64_t n);
int mclb_copy_htod(mclb_ctx *x, uint64_t dst, uint64_t src, uint64_t n);
uint64_t mclb_ctx_kstream(const mclb_ctx *x);
int mclb_bulk(mclb_ctx *x, uint64_t dev, uint64_t host, uint64_t bytes, int dir, int nstreams, mclb_bulk_res *r);
int mclb_cheat(mclb_ctx *x, const mclb_cheat_cfg *c, mclb_cheat_res *r);

enum { MCLB_HOOK_W_OBSERVED = 1, MCLB_HOOK_W_RAN = 2, MCLB_HOOK_W_DECIDED = 3, MCLB_HOOK_C_BEFORE_PUBLISH = 4,
       MCLB_HOOK_C_BEFORE_RETIRE = 5, MCLB_HOOK_W_START = 6, MCLB_HOOK_W_EXIT = 7, MCLB_HOOK_W_JOB_ENTER = 8,
       MCLB_HOOK_W_JOB_EXIT = 9 };
#ifdef MCLB_TEST_HOOKS
extern void (*mclb_test_hook)(int where, int who);
extern int mclb_test_fail_create_at;
extern int mclb_test_fail_join_at;
extern void (*mclb_test_gather_hook)(const void *dst, uint64_t bytes, int who);
extern uint64_t mclb_test_retire_ns;
extern uint64_t mclb_test_drain_ns;
#endif

#ifdef __cplusplus
}
#endif
#endif
