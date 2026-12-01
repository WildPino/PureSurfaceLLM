#include "pool.h"

#include <stdatomic.h>
#include <stdio.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#define MAX_THREADS 16

static struct {
    int n;
    pool_fn fn;
    void *arg;
    _Alignas(64) atomic_uint gen;
    _Alignas(64) atomic_int done;
    _Alignas(64) atomic_int quit;
    HANDLE threads[MAX_THREADS];
} P;

static void spin_pause(unsigned *spins) {
    if (++*spins < 20000) {
        __yield();
    } else {
        SwitchToThread();
        *spins = 0;
    }
}

static DWORD WINAPI worker(LPVOID p) {
    const int ith = (int)(intptr_t)p;
    unsigned seen = 0, spins = 0;
    for (;;) {
        unsigned g;
        while ((g = atomic_load_explicit(&P.gen, memory_order_acquire)) == seen) {
            if (atomic_load_explicit(&P.quit, memory_order_relaxed)) return 0;
            spin_pause(&spins);
        }
        seen = g;
        P.fn(P.arg, ith, P.n);
        atomic_fetch_add_explicit(&P.done, 1, memory_order_release);
    }
}

void pool_init(int n) {
    if (n < 1) n = 1;
    if (n > MAX_THREADS) n = MAX_THREADS;
    P.n = n;
    atomic_store(&P.gen, 0);
    atomic_store(&P.quit, 0);
    for (int i = 1; i < n; i++) {
        P.threads[i] = CreateThread(NULL, 0, worker, (LPVOID)(intptr_t)i, 0, NULL);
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
    atomic_fetch_add_explicit(&P.gen, 1, memory_order_release);
    fn(arg, 0, P.n);
    unsigned spins = 0;
    while (atomic_load_explicit(&P.done, memory_order_acquire) != P.n - 1) spin_pause(&spins);
}

void pool_shutdown(void) {
    atomic_store(&P.quit, 1);
    for (int i = 1; i < P.n; i++) {
        WaitForSingleObject(P.threads[i], INFINITE);
        CloseHandle(P.threads[i]);
    }
    P.n = 0;
}
