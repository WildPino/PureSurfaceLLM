// tgemv.c - ternary GEMV microbenchmark (NEON, SDOT) for Oryon / Snapdragon X.
//
// Question answered: can a NEON ternary matrix-vector kernel keep up with DRAM
// bandwidth on this CPU, or is it compute-bound?
//
// Weight format (2 bits per trit, like Q2_0 in spirit, our own layout):
//   - a row has K weights in {-1, 0, +1}, stored as codes {0, 1, 2} (code = w + 1);
//   - every 64 weights form a 16-byte chunk; byte i holds weights i, i+16, i+32, i+48
//     at bit offsets 0, 2, 4, 6, so one load + shift/mask gives 4 vectors of 16
//     consecutive weights (matches contiguous activations);
//   - one fp16 scale per 128 weights, stored in a separate array per row.
// Activations: int8 with one float scale per vector (per-tensor here).
// Trick: dot(w, x) = dot(code, x) - sum(x), with sum(x) precomputed per 128-block.
//
// Build: clang --target=arm64-pc-windows-msvc -O3 -march=armv8.7-a tgemv.c -o tgemv.exe
// Run:   tgemv.exe [K] [matrix_MiB] [reps]

#include <windows.h>
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAX_THREADS 64
#define BLK 128

typedef struct {
    const uint8_t *w;      // rows * K/4 bytes
    const __fp16 *s;       // rows * K/128 scales
    const int8_t *x;       // K activations
    const int32_t *xsum;   // K/128 block sums of x
    float xscale;
    float *y;
    int K;
    int r0, r1;
    volatile LONG *start, *ready;
} job_t;

static inline float row_dot(const uint8_t *w, const __fp16 *s, const int8_t *x,
                            const int32_t *xsum, int K) {
    const uint8x16_t m3 = vdupq_n_u8(3);
    float32x4_t accf = vdupq_n_f32(0.0f);
    for (int b = 0; b < K / BLK; b++) {
        int32x4_t acc = vdupq_n_s32(0);
        const uint8_t *wb = w + b * (BLK / 4);
        const int8_t *xb = x + b * BLK;
        // two 64-weight chunks per 128-block
        for (int c = 0; c < 2; c++) {
            uint8x16_t q = vld1q_u8(wb + c * 16);
            int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(q, m3));
            int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q, 2), m3));
            int8x16_t w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q, 4), m3));
            int8x16_t w3 = vreinterpretq_s8_u8(vshrq_n_u8(q, 6));
            const int8_t *xc = xb + c * 64;
            acc = vdotq_s32(acc, w0, vld1q_s8(xc));
            acc = vdotq_s32(acc, w1, vld1q_s8(xc + 16));
            acc = vdotq_s32(acc, w2, vld1q_s8(xc + 32));
            acc = vdotq_s32(acc, w3, vld1q_s8(xc + 48));
        }
        // lane 0 carries the block correction; the reduction happens once per row
        acc = vsetq_lane_s32(vgetq_lane_s32(acc, 0) - xsum[b], acc, 0);
        accf = vfmaq_n_f32(accf, vcvtq_f32_s32(acc), (float)s[b]);
    }
    return vaddvq_f32(accf);
}

static DWORD WINAPI worker(LPVOID arg) {
    job_t *j = (job_t *)arg;
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    InterlockedIncrement(j->ready);
    while (*j->start == 0) YieldProcessor();
    const size_t rb = (size_t)j->K / 4, rs = (size_t)j->K / BLK;
    for (int r = j->r0; r < j->r1; r++)
        j->y[r] = j->xscale * row_dot(j->w + r * rb, j->s + r * rs, j->x, j->xsum, j->K);
    return 0;
}

static double now_s(void) {
    static LARGE_INTEGER f = {0};
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

static double run(int nt, job_t *proto, int rows) {
    HANDLE th[MAX_THREADS];
    job_t jobs[MAX_THREADS];
    volatile LONG start = 0, ready = 0;
    for (int t = 0; t < nt; t++) {
        jobs[t] = *proto;
        jobs[t].r0 = (int)((long long)rows * t / nt);
        jobs[t].r1 = (int)((long long)rows * (t + 1) / nt);
        jobs[t].start = &start;
        jobs[t].ready = &ready;
        th[t] = CreateThread(NULL, 0, worker, &jobs[t], 0, NULL);
    }
    while (ready < nt) YieldProcessor();
    double t0 = now_s();
    InterlockedExchange(&start, 1);
    WaitForMultipleObjects(nt, th, TRUE, INFINITE);
    double dt = now_s() - t0;
    for (int t = 0; t < nt; t++) CloseHandle(th[t]);
    return dt;
}

int main(int argc, char **argv) {
    int K = argc > 1 ? atoi(argv[1]) : 5120;
    size_t mib = argc > 2 ? (size_t)atoi(argv[2]) : 1024;
    int reps = argc > 3 ? atoi(argv[3]) : 5;
    if (K % BLK) { fprintf(stderr, "K must be a multiple of %d\n", BLK); return 1; }

    PROCESS_POWER_THROTTLING_STATE pt = {0};
    pt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    pt.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &pt, sizeof(pt));
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);

    const size_t rb = (size_t)K / 4, rs = (size_t)K / BLK;
    int rows = (int)((mib << 20) / rb);
    uint8_t *w = (uint8_t *)VirtualAlloc(NULL, (size_t)rows * rb, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    __fp16 *s = (__fp16 *)malloc((size_t)rows * rs * sizeof(__fp16));
    int8_t *x = (int8_t *)malloc(K);
    int32_t *xsum = (int32_t *)calloc(K / BLK, sizeof(int32_t));
    float *y = (float *)malloc((size_t)rows * sizeof(float));
    if (!w || !s || !x || !y) { fprintf(stderr, "allocation failed\n"); return 1; }

    // Random ternary weights (~1/3 zeros), random scales and activations.
    uint32_t seed = 12345;
    #define RND() (seed = seed * 1664525u + 1013904223u, seed >> 8)
    for (size_t i = 0; i < (size_t)rows * rb; i++) {
        uint8_t b = 0;
        for (int k = 0; k < 4; k++) b |= (uint8_t)((RND() % 3) << (2 * k));
        w[i] = b;
    }
    for (size_t i = 0; i < (size_t)rows * rs; i++) s[i] = (__fp16)(0.01f + (RND() % 100) * 1e-4f);
    for (int i = 0; i < K; i++) { x[i] = (int8_t)((int)(RND() % 255) - 127); xsum[i / BLK] += x[i]; }

    job_t proto = { w, s, x, xsum, 0.02f, y, K, 0, 0, NULL, NULL };

    // Correctness: compare a few rows with a scalar reference.
    run(1, &proto, 64);
    double maxerr = 0;
    for (int r = 0; r < 64; r++) {
        double ref = 0;
        for (int b = 0; b < K / BLK; b++) {
            long long acc = 0;
            for (int k = 0; k < BLK; k++) {
                int idx = b * BLK + k, chunk = idx / 64, within = idx % 64;
                uint8_t byte = w[(size_t)r * rb + chunk * 16 + (within % 16)];
                int code = (byte >> (2 * (within / 16))) & 3;
                acc += (long long)(code - 1) * x[idx];
            }
            ref += (double)acc * (double)(float)s[(size_t)r * rs + b];
        }
        ref *= 0.02;
        double e = fabs(ref - y[r]) / (fabs(ref) + 1e-6);
        if (e > maxerr) maxerr = e;
    }
    printf("K=%d rows=%d matrix=%.0f MiB (+%.0f MiB scales), check max rel err=%.2e\n",
           K, rows, rows * (double)rb / 1048576.0, rows * rs * 2.0 / 1048576.0, maxerr);

    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int maxt = (int)si.dwNumberOfProcessors;
    double bytes = (double)rows * rb + (double)rows * rs * 2.0;
    double weights = (double)rows * K;
    printf("threads | GB/s (weights+scales) | Gweights/s | weights/cycle/core @3.4GHz\n");
    for (int nt = 1; nt <= maxt; nt++) {
        double best = 1e9;
        for (int r = 0; r < reps; r++) {
            double dt = run(nt, &proto, rows);
            if (dt < best) best = dt;
        }
        double gw = weights / best / 1e9;
        printf("%7d | %21.1f | %10.1f | %8.2f\n", nt, bytes / best / 1e9, gw, gw / (3.4 * nt));
        fflush(stdout);
    }
    return 0;
}
