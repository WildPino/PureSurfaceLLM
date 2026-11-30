// membw.c - multi-threaded memory bandwidth microbenchmark for Windows on ARM64.
//
// Measures sustained DRAM read, write and copy bandwidth with NEON loads/stores,
// for 1..N threads. Each thread streams over its own contiguous slice of a large
// buffer (default 2 GiB), which mirrors how a GEMV kernel streams weights.
//
// Build (MSVC ARM64):  cl /O2 /arch:armv8.2 membw.c
// Run:                 membw.exe [buffer_MiB] [reps]

#include <windows.h>
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX_THREADS 64

typedef enum { OP_READ, OP_WRITE, OP_COPY } op_t;

typedef struct {
    uint8_t *src;
    uint8_t *dst;
    size_t bytes;
    op_t op;
    volatile LONG *start_flag;
    volatile LONG *ready_count;
    uint64_t sink;
} job_t;

static void do_read(const uint8_t *p, size_t n, uint64_t *sink) {
    uint8x16_t a0 = vdupq_n_u8(0), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i < n; i += 128) {
        a0 = veorq_u8(a0, vld1q_u8(p + i));
        a1 = veorq_u8(a1, vld1q_u8(p + i + 16));
        a2 = veorq_u8(a2, vld1q_u8(p + i + 32));
        a3 = veorq_u8(a3, vld1q_u8(p + i + 48));
        a0 = veorq_u8(a0, vld1q_u8(p + i + 64));
        a1 = veorq_u8(a1, vld1q_u8(p + i + 80));
        a2 = veorq_u8(a2, vld1q_u8(p + i + 96));
        a3 = veorq_u8(a3, vld1q_u8(p + i + 112));
    }
    uint8x16_t a = veorq_u8(veorq_u8(a0, a1), veorq_u8(a2, a3));
    *sink += vgetq_lane_u64(vreinterpretq_u64_u8(a), 0) ^ vgetq_lane_u64(vreinterpretq_u64_u8(a), 1);
}

static void do_write(uint8_t *p, size_t n) {
    uint8x16_t v = vdupq_n_u8(0x5a);
    for (size_t i = 0; i < n; i += 64) {
        vst1q_u8(p + i, v);
        vst1q_u8(p + i + 16, v);
        vst1q_u8(p + i + 32, v);
        vst1q_u8(p + i + 48, v);
    }
}

static void do_copy(uint8_t *d, const uint8_t *s, size_t n) {
    for (size_t i = 0; i < n; i += 64) {
        uint8x16_t v0 = vld1q_u8(s + i), v1 = vld1q_u8(s + i + 16);
        uint8x16_t v2 = vld1q_u8(s + i + 32), v3 = vld1q_u8(s + i + 48);
        vst1q_u8(d + i, v0);
        vst1q_u8(d + i + 16, v1);
        vst1q_u8(d + i + 32, v2);
        vst1q_u8(d + i + 48, v3);
    }
}

static DWORD WINAPI worker(LPVOID arg) {
    job_t *j = (job_t *)arg;
    InterlockedIncrement(j->ready_count);
    while (*j->start_flag == 0) YieldProcessor();
    switch (j->op) {
        case OP_READ:  do_read(j->src, j->bytes, &j->sink); break;
        case OP_WRITE: do_write(j->dst, j->bytes); break;
        case OP_COPY:  do_copy(j->dst, j->src, j->bytes); break;
    }
    return 0;
}

static double now_s(void) {
    static LARGE_INTEGER f = {0};
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

// Runs one timed pass with `nt` threads; returns GB/s (1e9 bytes) of DRAM traffic.
static double run(op_t op, int nt, uint8_t *a, uint8_t *b, size_t total) {
    HANDLE th[MAX_THREADS];
    job_t jobs[MAX_THREADS];
    volatile LONG start = 0, ready = 0;
    size_t slice = (total / nt) & ~(size_t)4095;
    for (int t = 0; t < nt; t++) {
        jobs[t].src = a + (size_t)t * slice;
        jobs[t].dst = b + (size_t)t * slice;
        jobs[t].bytes = slice;
        jobs[t].op = op;
        jobs[t].start_flag = &start;
        jobs[t].ready_count = &ready;
        jobs[t].sink = 0;
        th[t] = CreateThread(NULL, 0, worker, &jobs[t], 0, NULL);
    }
    while (ready < nt) YieldProcessor();
    double t0 = now_s();
    InterlockedExchange(&start, 1);
    WaitForMultipleObjects(nt, th, TRUE, INFINITE);
    double dt = now_s() - t0;
    uint64_t sink = 0;
    for (int t = 0; t < nt; t++) { CloseHandle(th[t]); sink ^= jobs[t].sink; }
    if (sink == 0x123456789ull) printf(" ");  // keep the reads alive
    double traffic = (double)slice * nt * (op == OP_COPY ? 2.0 : 1.0);
    return traffic / dt / 1e9;
}

int main(int argc, char **argv) {
    size_t mib = argc > 1 ? (size_t)atoi(argv[1]) : 2048;
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    size_t total = mib << 20;

    // Opt out of EcoQoS (Windows may throttle non-foreground processes) and raise priority.
    PROCESS_POWER_THROTTLING_STATE pt = {0};
    pt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    pt.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    pt.StateMask = 0;
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &pt, sizeof(pt));
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);

    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int maxt = (int)si.dwNumberOfProcessors;
    if (maxt > MAX_THREADS) maxt = MAX_THREADS;

    uint8_t *a = (uint8_t *)VirtualAlloc(NULL, total, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    uint8_t *b = (uint8_t *)VirtualAlloc(NULL, total, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!a || !b) { fprintf(stderr, "allocation of 2 x %zu MiB failed\n", mib); return 1; }
    for (size_t i = 0; i < total; i += 4096) { a[i] = (uint8_t)i; b[i] = 0; }  // fault pages in

    printf("buffer %zu MiB, best of %d reps, GB/s = 1e9 bytes/s\n", mib, reps);
    printf("threads |   read   |  write   |  copy (r+w)\n");
    for (int nt = 1; nt <= maxt; nt++) {
        double best[3] = {0, 0, 0};
        for (int op = 0; op < 3; op++)
            for (int r = 0; r < reps; r++) {
                double g = run((op_t)op, nt, a, b, total);
                if (g > best[op]) best[op] = g;
            }
        printf("%7d | %8.1f | %8.1f | %8.1f\n", nt, best[0], best[1], best[2]);
        fflush(stdout);
    }
    VirtualFree(a, 0, MEM_RELEASE);
    VirtualFree(b, 0, MEM_RELEASE);
    return 0;
}
