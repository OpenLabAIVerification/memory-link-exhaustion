#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef uint64_t u64;
typedef uint32_t u32;

#define GOLDEN 0x9E3779B97F4A7C15ULL
#define M1 0xBF58476D1CE4E5B9ULL
#define M2 0x94D049BB133111EBULL
#define K_DATA 0x5851F42D4C957F2DULL
#define K_NONCE 0x589965CC75374CC3ULL
#define K_CHAIN 0xE7037ED1A0B428DBULL
#define K_ADDR 0xD6E8FEB86659FD93ULL
#define K_SLOT 0xA0761D6478BD642FULL
#define K_OUT 0x8EBC6AF09C88C6E3ULL
#define CHECK_NONCE_INDEX 0xFFFFFFFFFFFFFFFFULL
#define MAX_CONFIGS 256
#define MAX_SCRATCH_BYTES (64ULL << 20)

static inline u64 mix(u64 z) {
    z = (z ^ (z >> 30)) * M1;
    z = (z ^ (z >> 27)) * M2;
    return z ^ (z >> 31);
}
static u64 nonce_of(u64 seed, u64 r) { return mix(mix(seed ^ K_NONCE) + (r + 1) * GOLDEN); }

typedef struct { u32 chains, rounds, nu, group; } config_t;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    unsigned n, arrived, generation;
} barrier_t;
static void barrier_init(barrier_t* b, unsigned n) {
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->n = n; b->arrived = 0; b->generation = 0;
}
static void barrier_wait(barrier_t* b) {
    pthread_mutex_lock(&b->mu);
    unsigned gen = b->generation;
    if (++b->arrived == b->n) {
        b->arrived = 0; b->generation++;
        pthread_cond_broadcast(&b->cv);
    } else {
        while (gen == b->generation) pthread_cond_wait(&b->cv, &b->mu);
    }
    pthread_mutex_unlock(&b->mu);
}

enum { JOB_FILL, JOB_CHASE, JOB_EXIT };
static struct {
    int kind;
    u64* region; u64 M; u32 W; u64 dkey;
    config_t cfg; u64 nonce; int prefetch;
    u64* finals;
} job;
static unsigned n_threads;
static barrier_t bar_start, bar_done;
static u64* partial;
static volatile int scratch_failed;
static pthread_mutex_t fail_mu = PTHREAD_MUTEX_INITIALIZER;
static u64 scratch_v_words, scratch_addr_words;
static u64** scratch_v;
static u64** scratch_addr;

#ifdef MCL_TEST_COUNT_ALLOC
static volatile int in_timed;
static unsigned long long n_scratch_mallocs, n_scratch_mallocs_timed;
#endif
static void* scratch_malloc(size_t n) {
#ifdef MCL_TEST_COUNT_ALLOC
    pthread_mutex_lock(&fail_mu);
    n_scratch_mallocs++;
    if (in_timed) n_scratch_mallocs_timed++;
    pthread_mutex_unlock(&fail_mu);
#endif
#ifdef MCL_TEST_FAIL_SCRATCH
    (void)n;
    return NULL;
#else
    return malloc(n);
#endif
}

static void do_fill(unsigned t) {
    u64 n = job.M * job.W;
    u64 per = (n + n_threads - 1) / n_threads;
    u64 lo = per * t, hi = lo + per;
    if (hi > n) hi = n;
    for (u64 g = lo; g < hi; ++g) job.region[g] = mix(job.dkey + (g + 1) * GOLDEN);
}

static void alloc_scratch(unsigned t) {
    u64* v = (u64*)scratch_malloc(sizeof(u64) * (size_t)scratch_v_words);
    u64* addr = (u64*)scratch_malloc(sizeof(u64) * (size_t)scratch_addr_words);
    if (v == NULL || addr == NULL) {
        free(v);
        free(addr);
        v = addr = NULL;
        pthread_mutex_lock(&fail_mu);
        scratch_failed = 1;
        pthread_mutex_unlock(&fail_mu);
    } else {
        memset(v, 0, sizeof(u64) * (size_t)scratch_v_words);
        memset(addr, 0, sizeof(u64) * (size_t)scratch_addr_words);
    }
    scratch_v[t] = v;
    scratch_addr[t] = addr;
}

static void do_chase(unsigned t) {
    const config_t cfg = job.cfg;
    const u32 W = job.W, nu = cfg.nu, G = cfg.group;
    const u64 M = job.M;
    const u64* region = job.region;
    u64* v = scratch_v[t];
    u64* addr = scratch_addr[t];
    u64 x = 0;
    if (v == NULL || addr == NULL) {
        partial[t] = 0;
        return;
    }
    u64 n_groups = ((u64)cfg.chains + G - 1) / G;
    for (u64 g = t; g < n_groups; g += n_threads) {
        u64 first = g * G;
        u32 n = (u32)(((u64)cfg.chains - first) < G ? ((u64)cfg.chains - first) : G);
        for (u32 k = 0; k < n; ++k) v[k] = mix(job.nonce ^ mix((first + k + 1) * K_CHAIN));
        for (u32 r = 0; r < cfg.rounds; ++r) {
            for (u32 k = 0; k < n; ++k) {
                for (u32 s = 0; s < nu; ++s) {
                    u64 a = mix(v[k] ^ ((u64)(s + 1) * K_ADDR)) % M;
                    addr[(size_t)k * nu + s] = a;
                    if (job.prefetch) {
                        const char* p = (const char*)(region + a * W);
                        for (u32 off = 0; off < W * 8; off += 64) __builtin_prefetch(p + off, 0, 0);
                    }
                }
            }
            for (u32 k = 0; k < n; ++k) {
                u64 acc = 0;
                for (u32 s = 0; s < nu; ++s) {
                    const u64* line = region + addr[(size_t)k * nu + s] * W;
                    u64 d = 0;
                    for (u32 j = 0; j < W; ++j) d = mix(d ^ line[j]);
                    acc ^= mix(d ^ ((u64)(s + 1) * K_SLOT));
                }
                v[k] = mix(v[k] ^ acc);
            }
        }
        for (u32 k = 0; k < n; ++k) {
            x ^= mix(v[k] ^ ((first + k + 1) * K_OUT));
            if (job.finals) job.finals[first + k] = v[k];
        }
    }
    partial[t] = x;
}

static void* worker(void* arg) {
    unsigned t = (unsigned)(uintptr_t)arg;
    alloc_scratch(t);
    for (;;) {
        barrier_wait(&bar_start);
        if (job.kind == JOB_EXIT) return NULL;
        if (job.kind == JOB_FILL) do_fill(t);
        else do_chase(t);
        barrier_wait(&bar_done);
    }
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double run_job(void) {
    double t0 = now_s();
    barrier_wait(&bar_start);
    barrier_wait(&bar_done);
    return now_s() - t0;
}

static void die3(const char* msg) { fprintf(stderr, "mcl_cpu: %s\n", msg); fflush(stdout); exit(3); }

static u64 run_chase(config_t cfg, u64 nonce, int prefetch, u64* finals, double t_nonce,
                     double* secs, double* host_secs) {
    job.kind = JOB_CHASE; job.cfg = cfg; job.nonce = nonce; job.prefetch = prefetch;
    job.finals = finals;
#ifdef MCL_TEST_COUNT_ALLOC
    in_timed = 1;
#endif
    double t0 = now_s();
    barrier_wait(&bar_start);
    barrier_wait(&bar_done);
    u64 ans = 0;
    for (unsigned t = 0; t < n_threads; ++t) ans ^= partial[t];
    double t1 = now_s();
#ifdef MCL_TEST_COUNT_ALLOC
    in_timed = 0;
#endif
    *secs = t1 - t0;
    *host_secs = t1 - t_nonce;
    return ans;
}

static unsigned auto_threads(void) {
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) return (unsigned)CPU_COUNT(&set);
#endif
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (unsigned)n : 1;
}

static void die(const char* msg) { fprintf(stderr, "mcl_cpu: %s\n", msg); exit(2); }

static u64 parse_u64(const char* s, u64 lo, u64 hi, const char* name) {
    char msg[160];
    if (!s || !*s) { snprintf(msg, sizeof msg, "%s: empty value", name); die(msg); }
    for (const char* p = s; *p; ++p)
        if (*p < '0' || *p > '9') {
            snprintf(msg, sizeof msg, "%s: not an unsigned decimal integer: '%s'", name, s);
            die(msg);
        }
    errno = 0;
    unsigned long long v = strtoull(s, NULL, 10);
    if (errno == ERANGE || v < lo || v > hi) {
        snprintf(msg, sizeof msg, "%s: %s is outside [%llu, %llu]", name, s,
                 (unsigned long long)lo, (unsigned long long)hi);
        die(msg);
    }
    return (u64)v;
}

#define MAX_REPS 10000000ULL
#define MAX_WARMUP 1000000ULL
#define MAX_THREADS 4096ULL

int main(int argc, char** argv) {
    u64 M = 0, seed = 0, nonce_base = 0;
    u32 W = 0;
    unsigned threads = 0, reps = 1, warmup = 0;
    int prefetch = 1, check = 0, dump = 0;
    config_t cfgs[MAX_CONFIGS];
    int n_cfg = 0;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        const char* val = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (!strcmp(a, "--check")) { check = 1; continue; }
        if (!strcmp(a, "--dump-finals")) { dump = 1; continue; }
        if (!val) die("missing value");
        ++i;
        if (!strcmp(a, "--lines")) M = parse_u64(val, 1, ~0ULL, "--lines");
        else if (!strcmp(a, "--words")) W = (u32)parse_u64(val, 8, 32, "--words");
        else if (!strcmp(a, "--seed")) seed = parse_u64(val, 0, ~0ULL, "--seed");
        else if (!strcmp(a, "--threads")) threads = (unsigned)parse_u64(val, 0, MAX_THREADS, "--threads");
        else if (!strcmp(a, "--prefetch")) prefetch = (int)parse_u64(val, 0, 1, "--prefetch");
        else if (!strcmp(a, "--reps")) reps = (unsigned)parse_u64(val, 0, MAX_REPS, "--reps");
        else if (!strcmp(a, "--warmup")) warmup = (unsigned)parse_u64(val, 0, MAX_WARMUP, "--warmup");
        else if (!strcmp(a, "--nonce-base")) nonce_base = parse_u64(val, 0, ~0ULL - 1, "--nonce-base");
        else if (!strcmp(a, "--config")) {
            if (n_cfg >= MAX_CONFIGS) die("too many configs");
            char buf[128];
            if (strlen(val) >= sizeof buf) die("bad --config");
            strcpy(buf, val);
            char* f[4];
            char* p = buf;
            for (int k = 0; k < 4; ++k) {
                f[k] = p;
                char* colon = strchr(p, ':');
                if (k < 3) {
                    if (!colon) die("bad --config (want c:rounds:nu:group)");
                    *colon = 0;
                    p = colon + 1;
                } else if (colon) die("bad --config (want c:rounds:nu:group)");
            }
            cfgs[n_cfg].chains = (u32)parse_u64(f[0], 1, 0xFFFFFFFFULL, "--config chains");
            cfgs[n_cfg].rounds = (u32)parse_u64(f[1], 1, 0xFFFFFFFFULL, "--config rounds");
            cfgs[n_cfg].nu = (u32)parse_u64(f[2], 1, 65536, "--config fan-out");
            cfgs[n_cfg].group = (u32)parse_u64(f[3], 1, 4096, "--config group");
            if (8ULL * cfgs[n_cfg].group * (1ULL + cfgs[n_cfg].nu) > MAX_SCRATCH_BYTES)
                die("--config: group x fan-out needs more scratch per worker than MAX_SCRATCH_BYTES (64 MiB)");
            ++n_cfg;
        } else die("unknown option");
    }
    if (M < 1 || !(W == 8 || W == 16 || W == 32) || n_cfg == 0) die("need --lines, --words 8|16|32, --config");
    if (M > (~0ULL) / 8 / W) die("region too large");
    if (reps == 0 && !(check || dump)) die("--reps 0 is only allowed with --check or --dump-finals");
    {
        u64 n_launch = (u64)(warmup + (u64)reps) * (u64)n_cfg;
        if (n_launch > 0 && nonce_base > CHECK_NONCE_INDEX - 1 - n_launch) die("--nonce-base too large");
    }
    n_threads = threads ? threads : auto_threads();

    size_t bytes = (size_t)(M * W * 8);
    double ta = now_s();
    u64* region = (u64*)mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (region == MAP_FAILED) die3("mmap of the region failed");
    const char* huge = "n/a";
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    huge = madvise(region, bytes, MADV_HUGEPAGE) == 0 ? "ok" : "failed";
#endif
    partial = (u64*)calloc(n_threads, sizeof(u64));
    if (partial == NULL) die3("allocation of the per-thread answers failed");
    scratch_v_words = scratch_addr_words = 1;
    for (int k = 0; k < n_cfg; ++k) {
        if (cfgs[k].group > scratch_v_words) scratch_v_words = cfgs[k].group;
        if ((u64)cfgs[k].group * cfgs[k].nu > scratch_addr_words) scratch_addr_words = (u64)cfgs[k].group * cfgs[k].nu;
    }
    scratch_v = (u64**)calloc(n_threads, sizeof(u64*));
    scratch_addr = (u64**)calloc(n_threads, sizeof(u64*));
    if (scratch_v == NULL || scratch_addr == NULL) die3("allocation of the worker scratch table failed");
    barrier_init(&bar_start, n_threads + 1);
    barrier_init(&bar_done, n_threads + 1);
    pthread_t* th = (pthread_t*)malloc(sizeof(pthread_t) * n_threads);
    if (th == NULL) die3("allocation of the thread handles failed");
    for (unsigned t = 0; t < n_threads; ++t)
        if (pthread_create(&th[t], NULL, worker, (void*)(uintptr_t)t) != 0) die("pthread_create failed");

    job.kind = JOB_FILL; job.region = region; job.M = M; job.W = W; job.dkey = mix(seed ^ K_DATA);
    double fill_s = run_job();
    {
        pthread_mutex_lock(&fail_mu);
        int failed = scratch_failed;
        pthread_mutex_unlock(&fail_mu);
        if (failed) die3("a worker could not allocate its scratch (malloc failed); no result for this launch");
    }
    printf("# threads=%u\n# lines=%llu\n# words=%u\n# bytes=%llu\n# madvise_hugepage=%s\n",
           n_threads, (unsigned long long)M, W, (unsigned long long)bytes, huge);
    printf("# scratch_words_per_worker=%llu\n# scratch_allocated=before_fill_by_each_worker\n",
           (unsigned long long)(scratch_v_words + scratch_addr_words));
    printf("# fill_seconds=%.6f\n# prefetch=%d\n# setup_seconds=%.6f\n", fill_s, prefetch,
           now_s() - ta);
    fflush(stdout);

    if (check || dump) {
        u64 cn = nonce_of(seed, CHECK_NONCE_INDEX);
        for (int k = 0; k < n_cfg; ++k) {
            u64* finals = dump ? (u64*)calloc(cfgs[k].chains, sizeof(u64)) : NULL;
            if (dump && finals == NULL) die3("allocation of the per-chain values failed");
            double s, hs;
            u64 ans = run_chase(cfgs[k], cn, prefetch, finals, now_s(), &s, &hs);
            printf("check,%d,%016llx\n", k, (unsigned long long)ans);
            if (dump) {
                for (u32 i = 0; i < cfgs[k].chains; ++i)
                    printf("final,%d,%u,%016llx\n", k, i, (unsigned long long)finals[i]);
                free(finals);
            }
        }
        fflush(stdout);
    }

    u64 launch = 0;
    for (unsigned rep = 0; rep < warmup + reps; ++rep) {
        for (int k = 0; k < n_cfg; ++k) {
            u64 ni = nonce_base + launch++;
            u64 nv = nonce_of(seed, ni);
            double t_nonce = now_s();
            double s, hs;
            u64 ans = run_chase(cfgs[k], nv, prefetch, NULL, t_nonce, &s, &hs);
            printf("row,%d,%u,%d,%llu,%016llx,%u,%u,%u,%u,%u,%d,%.9f,%.9f,%016llx\n", k,
                   rep < warmup ? rep : rep - warmup, rep < warmup ? 1 : 0, (unsigned long long)ni,
                   (unsigned long long)nv, cfgs[k].chains, cfgs[k].rounds, cfgs[k].nu, cfgs[k].group,
                   n_threads, prefetch, s, hs, (unsigned long long)ans);
            fflush(stdout);
        }
    }
    job.kind = JOB_EXIT;
    barrier_wait(&bar_start);
    for (unsigned t = 0; t < n_threads; ++t) pthread_join(th[t], NULL);
#ifdef MCL_TEST_COUNT_ALLOC
    printf("# test_scratch_mallocs=%llu\n# test_scratch_mallocs_in_timed=%llu\n", n_scratch_mallocs,
           n_scratch_mallocs_timed);
#endif
    for (unsigned t = 0; t < n_threads; ++t) {
        free(scratch_v[t]);
        free(scratch_addr[t]);
    }
    munmap(region, bytes);
    return 0;
}
