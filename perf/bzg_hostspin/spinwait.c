// LD_PRELOAD probe for ttnn's host-side device waits (BZG row bzg-hostspin).
//
// tt-metal polls the completion queue (its completion-reader thread, the reader pool) and the prefetch
// queue (the issuing thread) in loop_and_wait_with_timeout. With TT_METAL_OPERATION_TIMEOUT_SECONDS
// unset that loop is a bare busy spin; set, every iteration ends in std::this_thread::yield(), which
// libtt_metal.so calls through its PLT as sched_yield. This library replaces that sched_yield so the
// wait policy can be switched at run time, in one process, between ABBA arms:
//
//   0 yield   the real sched_yield (what the env knob alone gives)
//   1 spin    return at once, no syscall: the default busy loop plus four clock reads per iteration
//   2 pause   a: number of PAUSE instructions per iteration, no syscall
//   3 sleep   nanosleep(a ns) with this thread's timer slack set to 1 ns
//   4 hybrid  PAUSE while the current wait is younger than b ns, then nanosleep(a ns)
//
// spinwait_set(mode, a, b) switches; spinwait_stats(out[3]) reads calls, waits, ns slept and resets
// them. A "wait" starts at a call more than 200 us after the same thread's previous call.
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdatomic.h>
#include <stdint.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static _Atomic int g_mode = 0;
static _Atomic long g_a = 32, g_b = 50000;
static _Atomic long g_calls, g_waits, g_slept;
static __thread long t_last, t_start;
static __thread int t_slack;

static inline long now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000L + ts.tv_nsec;
}

static void nap(long ns) {
    if (!t_slack) {
        prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
        t_slack = 1;
    }
    struct timespec ts = {ns / 1000000000L, ns % 1000000000L};
    long t0 = now_ns();
    nanosleep(&ts, 0);
    atomic_fetch_add_explicit(&g_slept, now_ns() - t0, memory_order_relaxed);
}

static void pause_n(long n) {
    for (long i = 0; i < n; i++) _mm_pause();
}

int sched_yield(void) {
    int mode = atomic_load_explicit(&g_mode, memory_order_relaxed);
    long a = atomic_load_explicit(&g_a, memory_order_relaxed);
    long t = now_ns();
    atomic_fetch_add_explicit(&g_calls, 1, memory_order_relaxed);
    if (t - t_last > 200000) {
        t_start = t;
        atomic_fetch_add_explicit(&g_waits, 1, memory_order_relaxed);
    }
    t_last = t;
    switch (mode) {
    case 1:
        return 0;
    case 2:
        pause_n(a);
        return 0;
    case 3:
        nap(a);
        break;
    case 4:
        if (t - t_start < atomic_load_explicit(&g_b, memory_order_relaxed)) pause_n(32);
        else nap(a);
        break;
    default:
        return (int)syscall(SYS_sched_yield);
    }
    t_last = now_ns();
    return 0;
}

void spinwait_set(int mode, long a, long b) {
    atomic_store(&g_a, a);
    atomic_store(&g_b, b);
    atomic_store(&g_mode, mode);
}

void spinwait_stats(long out[3]) {
    out[0] = atomic_exchange(&g_calls, 0);
    out[1] = atomic_exchange(&g_waits, 0);
    out[2] = atomic_exchange(&g_slept, 0);
}
