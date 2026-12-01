// Persistent thread pool. Workers spin on a generation counter so that dispatching a job costs well under a
// microsecond (a decode step dispatches several hundred jobs). The calling thread is worker 0.
#pragma once

typedef void (*pool_fn)(void *arg, int ith, int nth);

void pool_init(int n_threads);
int pool_size(void);
void pool_run(pool_fn fn, void *arg);  // runs fn(arg, ith, nth) on every thread and waits for all
void pool_shutdown(void);
