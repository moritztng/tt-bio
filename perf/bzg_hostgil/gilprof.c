/* Exact per-thread CPython GIL hold & wait profiler via LD_PRELOAD (diagnostic only).
 *
 * Identifies CPython 3.10's exact gil->mutex and gil->cond at calibration time (a sentinel
 * thread blocks in take_gil -> pthread_cond_timedwait while main holds the GIL), then tracks
 * every take_gil / drop_gil critical section with a single pointer compare on g_gil_mutex.
 *
 * Build: gcc -O2 -shared -fPIC -o gilprof.so gilprof.c -ldl -lpthread
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define MAX_THREADS 64

typedef struct {
    int tid;
    char name[32];
    uint64_t acquires;
    uint64_t contended;
    uint64_t handoffs_in;
    uint64_t hold_ns;
    uint64_t wait_ns;
    uint64_t cond_wait_ns;
    uint64_t max_wait_ns;
    uint64_t max_hold_ns;
    uint64_t hist_wait[6]; /* <0.05ms, <0.2ms, <1ms, <5ms, <20ms, >=20ms */
} ThreadStats;

static int (*real_mutex_lock)(pthread_mutex_t *) = NULL;
static int (*real_mutex_unlock)(pthread_mutex_t *) = NULL;
static int (*real_cond_timedwait)(pthread_cond_t *, pthread_mutex_t *, const struct timespec *) = NULL;
static int (*real_cond_wait)(pthread_cond_t *, pthread_mutex_t *) = NULL;
static int (*real_cond_signal)(pthread_cond_t *) = NULL;

static void *volatile g_gil_mutex = NULL;
static void *volatile g_gil_cond = NULL;
static volatile int g_calibrating = 0;
static volatile int g_sentinel_tid = 0;
static volatile int g_enabled = 0;

static ThreadStats g_stats[MAX_THREADS];
static int g_nthreads = 0;
static int g_holder_tid = 0;
static uint64_t g_hold_start_ns = 0;
static int g_last_holder_tid = 0;

static __thread int tls_tid = 0;
static __thread int tls_in_gil_cs = 0;
static __thread int tls_saw_signal = 0;
static __thread int tls_saw_cond_wait = 0;
static __thread uint64_t tls_enter_ns = 0;
static __thread uint64_t tls_cond_ns = 0;

static inline int get_tid(void) {
    if (!tls_tid) tls_tid = (int)syscall(SYS_gettid);
    return tls_tid;
}

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static ThreadStats *slot_for(int tid) {
    for (int i = 0; i < g_nthreads; i++) {
        if (g_stats[i].tid == tid) return &g_stats[i];
    }
    if (g_nthreads < MAX_THREADS) {
        ThreadStats *s = &g_stats[g_nthreads++];
        memset(s, 0, sizeof(*s));
        s->tid = tid;
        pthread_getname_np(pthread_self(), s->name, sizeof(s->name));
        return s;
    }
    return &g_stats[MAX_THREADS - 1];
}

static void *resolve_cond_sym(const char *name) {
    /* On glibc >= 2.34, unversioned dlsym(RTLD_NEXT, "pthread_cond_*") resolves
     * to the legacy @GLIBC_2.2.5 symbol, which corrupts GLIBC_2.3.2 condvars and
     * deadlocks C++ std::condition_variable (e.g. ttnn worker pools). */
    void *fn = dlvsym(RTLD_NEXT, name, "GLIBC_2.3.2");
    if (!fn) fn = dlsym(RTLD_NEXT, name);
    return fn;
}

static void init_syms(void) {
    if (!real_mutex_lock) real_mutex_lock = dlsym(RTLD_NEXT, "pthread_mutex_lock");
    if (!real_mutex_unlock) real_mutex_unlock = dlsym(RTLD_NEXT, "pthread_mutex_unlock");
    if (!real_cond_timedwait) real_cond_timedwait = resolve_cond_sym("pthread_cond_timedwait");
    if (!real_cond_wait) real_cond_wait = resolve_cond_sym("pthread_cond_wait");
    if (!real_cond_signal) real_cond_signal = resolve_cond_sym("pthread_cond_signal");
}

__attribute__((constructor))
static void gilprof_ctor(void) {
    init_syms();
}

/* Python-callable control API */
void gilprof_begin_calibrate(int sentinel_tid) {
    g_sentinel_tid = sentinel_tid;
    g_gil_mutex = NULL;
    g_gil_cond = NULL;
    g_calibrating = 1;
}

int gilprof_calibrated(void) {
    return (g_gil_mutex != NULL && g_gil_cond != NULL) ? 1 : 0;
}

void gilprof_start(void) {
    pthread_mutex_t *gm = (pthread_mutex_t *)g_gil_mutex;
    if (gm) real_mutex_lock(gm);
    g_enabled = 0;
    g_nthreads = 0;
    memset(g_stats, 0, sizeof(g_stats));
    g_holder_tid = get_tid();
    g_last_holder_tid = g_holder_tid;
    g_hold_start_ns = now_ns();
    g_enabled = 1;
    if (gm) real_mutex_unlock(gm);
}

void gilprof_stop(void) {
    pthread_mutex_t *gm = (pthread_mutex_t *)g_gil_mutex;
    if (gm) real_mutex_lock(gm);
    if (g_enabled && g_holder_tid) {
        uint64_t t = now_ns();
        ThreadStats *s = slot_for(g_holder_tid);
        uint64_t h = t - g_hold_start_ns;
        s->hold_ns += h;
        if (h > s->max_hold_ns) s->max_hold_ns = h;
    }
    g_enabled = 0;
    if (gm) real_mutex_unlock(gm);
}

int gilprof_dump_json(char *buf, int buflen) {
    int pos = snprintf(buf, buflen, "[");
    for (int i = 0; i < g_nthreads; i++) {
        ThreadStats *s = &g_stats[i];
        pos += snprintf(
            buf + pos, buflen - pos,
            "%s{\"tid\":%d,\"name\":\"%s\",\"acquires\":%llu,\"contended\":%llu,"
            "\"handoffs_in\":%llu,\"hold_s\":%.6f,\"wait_s\":%.6f,\"cond_wait_s\":%.6f,"
            "\"max_wait_ms\":%.3f,\"max_hold_ms\":%.3f,"
            "\"hist_wait\":[%llu,%llu,%llu,%llu,%llu,%llu]}",
            i ? "," : "", s->tid, s->name,
            (unsigned long long)s->acquires, (unsigned long long)s->contended,
            (unsigned long long)s->handoffs_in,
            s->hold_ns / 1e9, s->wait_ns / 1e9, s->cond_wait_ns / 1e9,
            s->max_wait_ns / 1e6, s->max_hold_ns / 1e6,
            (unsigned long long)s->hist_wait[0], (unsigned long long)s->hist_wait[1],
            (unsigned long long)s->hist_wait[2], (unsigned long long)s->hist_wait[3],
            (unsigned long long)s->hist_wait[4], (unsigned long long)s->hist_wait[5]
        );
        if (pos >= buflen - 16) break;
    }
    pos += snprintf(buf + pos, buflen - pos, "]");
    return pos;
}

int pthread_mutex_lock(pthread_mutex_t *m) {
    if (!real_mutex_lock) init_syms();
    if (g_enabled && (void *)m == g_gil_mutex) {
        uint64_t t0 = now_ns();
        int rc = real_mutex_lock(m);
        tls_in_gil_cs = 1;
        tls_saw_signal = 0;
        tls_saw_cond_wait = 0;
        tls_enter_ns = t0;
        tls_cond_ns = 0;
        return rc;
    }
    return real_mutex_lock(m);
}

int pthread_cond_timedwait(pthread_cond_t *c, pthread_mutex_t *m, const struct timespec *abstime) {
    if (!real_cond_timedwait) init_syms();
    if (g_calibrating && get_tid() == g_sentinel_tid && g_gil_cond == NULL) {
        g_gil_mutex = (void *)m;
        g_gil_cond = (void *)c;
        g_calibrating = 0;
    }
    if (g_enabled && tls_in_gil_cs && (void *)c == g_gil_cond) {
        uint64_t t0 = now_ns();
        int rc = real_cond_timedwait(c, m, abstime);
        tls_cond_ns += now_ns() - t0;
        tls_saw_cond_wait = 1;
        return rc;
    }
    return real_cond_timedwait(c, m, abstime);
}

int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m) {
    if (!real_cond_wait) init_syms();
    if (g_calibrating && get_tid() == g_sentinel_tid && g_gil_cond == NULL) {
        g_gil_mutex = (void *)m;
        g_gil_cond = (void *)c;
        g_calibrating = 0;
    }
    if (g_enabled && tls_in_gil_cs && (void *)c == g_gil_cond) {
        uint64_t t0 = now_ns();
        int rc = real_cond_wait(c, m);
        tls_cond_ns += now_ns() - t0;
        tls_saw_cond_wait = 1;
        return rc;
    }
    return real_cond_wait(c, m);
}

int pthread_cond_signal(pthread_cond_t *c) {
    if (!real_cond_signal) init_syms();
    if (g_enabled && tls_in_gil_cs && (void *)c == g_gil_cond) {
        uint64_t t = now_ns();
        int tid = get_tid();
        ThreadStats *s = slot_for(tid);
        if (g_holder_tid == tid && g_hold_start_ns) {
            uint64_t h = t - g_hold_start_ns;
            s->hold_ns += h;
            if (h > s->max_hold_ns) s->max_hold_ns = h;
        }
        g_holder_tid = 0;
        tls_saw_signal = 1;
    }
    return real_cond_signal(c);
}

int pthread_mutex_unlock(pthread_mutex_t *m) {
    if (!real_mutex_unlock) init_syms();
    if (g_enabled && tls_in_gil_cs && (void *)m == g_gil_mutex) {
        if (!tls_saw_signal) {
            /* take_gil: thread just acquired the GIL */
            uint64_t t1 = now_ns();
            int tid = get_tid();
            ThreadStats *s = slot_for(tid);
            uint64_t w = t1 - tls_enter_ns;
            s->acquires++;
            s->wait_ns += w;
            s->cond_wait_ns += tls_cond_ns;
            if (w > s->max_wait_ns) s->max_wait_ns = w;
            if (tls_saw_cond_wait) {
                s->contended++;
                if (w < 50000ULL) s->hist_wait[0]++;
                else if (w < 200000ULL) s->hist_wait[1]++;
                else if (w < 1000000ULL) s->hist_wait[2]++;
                else if (w < 5000000ULL) s->hist_wait[3]++;
                else if (w < 20000000ULL) s->hist_wait[4]++;
                else s->hist_wait[5]++;
            }
            if (g_last_holder_tid && g_last_holder_tid != tid) {
                s->handoffs_in++;
            }
            g_holder_tid = tid;
            g_last_holder_tid = tid;
            g_hold_start_ns = t1;
        }
        tls_in_gil_cs = 0;
        return real_mutex_unlock(m);
    }
    return real_mutex_unlock(m);
}
