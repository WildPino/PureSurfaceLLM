#include "pool.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#pragma comment(lib, "synchronization")  // WaitOnAddress, WakeByAddressAll

#define MAX_THREADS 16
// A worker that has had no job for this long stops spinning and sleeps until the next one, so that an idle model
// (e.g. waiting for the next chat message) does not keep every core busy. Jobs within a decode step are microseconds
// apart, but one worker can stall for milliseconds on a page fault while experts page back in from the SSD; with a
// 5 ms threshold the others parked during generation and paid a wake-up per stall, hence 100 ms.
#define PARK_AFTER_MS 100

static struct {
    int n;
    pool_fn fn;
    void *arg;
    _Alignas(64) atomic_uint gen;
    _Alignas(64) atomic_int done;
    _Alignas(64) atomic_int quit;
    _Alignas(64) atomic_int sleepers;  // workers parked in WaitOnAddress on gen
    atomic_int parks;                  // times a worker parked (PSL_POOL_STATS=1 prints it at shutdown)
    HANDLE threads[MAX_THREADS];
} P;

static LONGLONG park_ticks;  // PARK_AFTER_MS in QueryPerformanceCounter ticks

static LONGLONG qpc(void) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return t.QuadPart;
}

static void spin_pause(unsigned *spins) {
    if (++*spins < 20000) {
        __yield();
    } else {
        SwitchToThread();
        *spins = 0;
    }
}

// Waits until gen differs from seen: spins first, then parks. The sleepers count and gen are both accessed
// sequentially consistently, so either pool_run sees the parked worker and wakes it, or the worker sees the new gen
// before waiting; WaitOnAddress also returns at once if gen already differs from seen.
static unsigned wait_gen(unsigned seen) {
    unsigned g, spins = 0, polls = 0;
    LONGLONG t0 = 0;
    while ((g = atomic_load_explicit(&P.gen, memory_order_acquire)) == seen) {
        if (atomic_load_explicit(&P.quit, memory_order_relaxed)) return g;
        spin_pause(&spins);
        if ((++polls & 4095) == 0) {
            if (!t0) {
                t0 = qpc();
            } else if (qpc() - t0 > park_ticks) {
                atomic_fetch_add(&P.sleepers, 1);
                atomic_fetch_add_explicit(&P.parks, 1, memory_order_relaxed);
                while ((g = atomic_load(&P.gen)) == seen && !atomic_load(&P.quit))
                    WaitOnAddress((volatile void *)&P.gen, &seen, sizeof seen, INFINITE);
                atomic_fetch_sub(&P.sleepers, 1);
                return g;
            }
        }
    }
    return g;
}

static DWORD WINAPI worker(LPVOID p) {
    const int ith = (int)(intptr_t)p;
    unsigned seen = 0;
    for (;;) {
        seen = wait_gen(seen);
        if (atomic_load_explicit(&P.quit, memory_order_relaxed)) return 0;
        P.fn(P.arg, ith, P.n);
        atomic_fetch_add_explicit(&P.done, 1, memory_order_release);
    }
}

// Opts a thread out of Windows power throttling (EcoQoS), which otherwise may run a process without a foreground
// window at lower clocks.
static void no_power_throttling(HANDLE thread) {
    THREAD_POWER_THROTTLING_STATE st = {THREAD_POWER_THROTTLING_CURRENT_VERSION,
                                        THREAD_POWER_THROTTLING_EXECUTION_SPEED, 0};
    SetThreadInformation(thread, ThreadPowerThrottling, &st, sizeof st);
}

void pool_init(int n) {
    if (n < 1) n = 1;
    if (n > MAX_THREADS) n = MAX_THREADS;
    P.n = n;
    atomic_store(&P.gen, 0);
    atomic_store(&P.quit, 0);
    atomic_store(&P.sleepers, 0);
    atomic_store(&P.parks, 0);
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    park_ticks = f.QuadPart * PARK_AFTER_MS / 1000;
    // every parallel region waits for its slowest thread, so a worker preempted by another process stalls them all:
    // run above normal priority, and never at reduced clocks
    PROCESS_POWER_THROTTLING_STATE ps = {PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                                         PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0};
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &ps, sizeof ps);
    SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
    no_power_throttling(GetCurrentThread());
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    for (int i = 1; i < n; i++) {
        P.threads[i] = CreateThread(NULL, 0, worker, (LPVOID)(intptr_t)i, 0, NULL);
        no_power_throttling(P.threads[i]);
        SetThreadPriority(P.threads[i], THREAD_PRIORITY_ABOVE_NORMAL);
    }
}

int pool_size(void) { return P.n; }

void pool_run(pool_fn fn, void *arg) {
    if (P.n == 1) {
        fn(arg, 0, 1);
        return;
    }
    P.fn = fn;
    P.arg = arg;
    atomic_store_explicit(&P.done, 0, memory_order_relaxed);
    atomic_fetch_add(&P.gen, 1);
    if (atomic_load(&P.sleepers)) WakeByAddressAll((void *)&P.gen);
    fn(arg, 0, P.n);
    unsigned spins = 0;
    while (atomic_load_explicit(&P.done, memory_order_acquire) != P.n - 1) spin_pause(&spins);
}

void pool_shutdown(void) {
    // bump gen too: a worker that checked quit just before parking compares gen in WaitOnAddress, not quit
    atomic_store(&P.quit, 1);
    atomic_fetch_add(&P.gen, 1);
    WakeByAddressAll((void *)&P.gen);
    for (int i = 1; i < P.n; i++) {
        WaitForSingleObject(P.threads[i], INFINITE);
        CloseHandle(P.threads[i]);
    }
    const char *st = getenv("PSL_POOL_STATS");
    if (st && *st == '1') fprintf(stderr, "pool: %d worker parks\n", atomic_load(&P.parks));
    P.n = 0;
}
