// psl: PureSurface LLM engine, command line.
//
//   psl -m model.psw (--tokens 2,105,2364 | --tokens-file ids.txt) [-n 32] [-t 8] [--ctx 4096] [--dump out.bin] [--ref]
//
// Feeds the prompt tokens one by one, then generates n tokens greedily, printing each token with its timing.
// --prefetch asks Windows to page in the selected experts right after the router.
// --lock pins the always-read weights in RAM.
// --warm touches every page of the model once before running.
// -r N runs the whole prompt + generation N times in the same process (warm measurements, as llama-bench does).
// --text prints only the generated text (statistics go to stderr).
// --bench measures the kernel throughput per weight type instead.
// --ref uses the reference (dequantize + float) row kernels instead of the NEON ones.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>

#include "bench.h"
#include "gemma4.h"
#include "ops.h"
#include "pool.h"

static double now_s(void) {
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
}

static void print_token(const model *m, int t) {
    // SentencePiece-style text: U+2581 is a space, <0xNN> is a raw byte
    const char *s = m->tok_text[t];
    uint32_t n = m->tok_len[t];
    if (n == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
        putchar((int)strtol(s + 3, NULL, 16));
        return;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (i + 2 < n && (uint8_t)s[i] == 0xE2 && (uint8_t)s[i + 1] == 0x96 && (uint8_t)s[i + 2] == 0x81) {
            putchar(' ');
            i += 2;
        } else {
            putchar(s[i]);
        }
    }
}

// --warm: touch every page of the mapping once, in parallel, so that the first tokens do not pay the soft faults
typedef struct {
    const volatile uint8_t *base;
    uint64_t size;
    volatile uint32_t sink[64];
} warm_job;

static void warm_worker(void *arg, int ith, int nth) {
    warm_job *j = arg;
    const uint64_t pages = (j->size + 4095) / 4096, p0 = pages * ith / nth, p1 = pages * (ith + 1) / nth;
    uint32_t s = 0;
    for (uint64_t p = p0; p < p1; p++) s += j->base[p * 4096];
    j->sink[ith & 63] = s;
}

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[b]) b = i;
    return b;
}

int main(int argc, char **argv) {
    const char *path = NULL, *tokens = NULL, *dump_path = NULL;
    int n_gen = 0, threads = 8, ctx = 4096, ref = 0, quiet = 0, bench = 0, text = 0, n_done = 0, lock = 0, prefetch = 0, profile = 0,
        warm = 0, reps = 1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(a, "-m")) path = v, i++;
        else if (!strcmp(a, "--tokens")) tokens = v, i++;
        else if (!strcmp(a, "--tokens-file")) {
            FILE *tf = fopen(v, "rb");
            if (!tf) {
                fprintf(stderr, "cannot open %s\n", v);
                return 1;
            }
            static char tbuf[1 << 20];
            tbuf[fread(tbuf, 1, sizeof tbuf - 1, tf)] = 0;
            fclose(tf);
            tokens = tbuf;
            i++;
        }
        else if (!strcmp(a, "-n")) n_gen = atoi(v), i++;
        else if (!strcmp(a, "-t")) threads = atoi(v), i++;
        else if (!strcmp(a, "--ctx")) ctx = atoi(v), i++;
        else if (!strcmp(a, "--dump")) dump_path = v, i++;
        else if (!strcmp(a, "--ref")) ref = 1;
        else if (!strcmp(a, "-q")) quiet = 1;
        else if (!strcmp(a, "--bench")) bench = 1;
        else if (!strcmp(a, "--text")) text = 1;
        else if (!strcmp(a, "--lock")) lock = 1;
        else if (!strcmp(a, "--prefetch")) prefetch = 1;
        else if (!strcmp(a, "--profile")) profile = 1;
        else if (!strcmp(a, "--warm")) warm = 1;
        else if (!strcmp(a, "-r")) reps = atoi(v), i++;
        else {
            fprintf(stderr, "unknown argument %s\n", a);
            return 1;
        }
    }
    if (!path || (!tokens && !bench)) {
        fprintf(stderr, "usage: psl -m model.psw --tokens 2,105,... [-n gen] [-t threads] [--ctx n] [--dump f] [--ref]\n");
        return 1;
    }
    static int prompt[65536];
    int n_prompt = 0;
    for (const char *p = tokens ? tokens : ""; *p && n_prompt < 65536;) {
        prompt[n_prompt++] = atoi(p);
        while (*p && *p != ',') p++;
        if (*p == ',') p++;
    }

    pool_init(threads);
    matvec_set_mode(ref ? 0 : 1);
    model m;
    double t0 = now_s();
    if (model_load(&m, path, ctx) != 0) return 1;
    fprintf(stderr, "loaded %s in %.2f s (%u layers, %u experts, %d threads, %s kernels)\n", path, now_s() - t0,
            m.hp.n_layer, m.hp.n_expert, threads, ref ? "reference" : "NEON");
    m.prefetch = prefetch;
    if (lock) {
        t0 = now_s();
        if (psw_lock_hot(&m.f) == 0)
            fprintf(stderr, "locked %.2f GB of always-read weights in RAM in %.2f s\n", m.f.hdr->hot_size / 1e9,
                    now_s() - t0);
    }
    if (warm) {
        t0 = now_s();
        static warm_job wj;
        wj.base = m.f.base;
        wj.size = m.f.size;
        pool_run(warm_worker, &wj);
        MEMORYSTATUSEX ms;
        memset(&ms, 0, sizeof ms);
        ms.dwLength = sizeof ms;
        GlobalMemoryStatusEx(&ms);
        fprintf(stderr, "touched %.2f GB in %.2f s, %.2f GB of RAM still available\n", m.f.size / 1e9, now_s() - t0,
                ms.ullAvailPhys / 1e9);
    }
    if (bench) {
        run_kernel_bench(&m, 5);
        model_free(&m);
        pool_shutdown();
        return 0;
    }
    if (dump_path) {
        m.dump = fopen(dump_path, "wb");
        if (!m.dump) {
            fprintf(stderr, "cannot open %s\n", dump_path);
            return 1;
        }
    }

    for (int rep = 0; rep < reps; rep++) {
        n_done = 0;
        int tok = prompt[0];
        double t_prompt = 0, t_gen = 0;
        DWORD faults0 = 0;
        for (int pos = 0; pos < n_prompt + n_gen && pos < ctx; pos++) {
            if (pos < n_prompt) tok = prompt[pos];
            if (pos == n_prompt) {
                model_profile_reset();  // the profile covers generation only
                PROCESS_MEMORY_COUNTERS pmc;
                K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
                faults0 = pmc.PageFaultCount;
            }
            t0 = now_s();
            const float *logits = model_forward(&m, tok, pos);
            const double dt = now_s() - t0;
            if (m.dump) {
                const float tf = (float)tok;
                const uint32_t len = 6, nd = 1;
                const int64_t ne[4] = {1, 1, 1, 1};
                const uint64_t n1 = 1;
                fwrite(&len, 4, 1, m.dump);
                fwrite("tokens", 1, 6, m.dump);
                fwrite(&pos, 4, 1, m.dump);
                fwrite(&nd, 4, 1, m.dump);
                fwrite(ne, 8, 4, m.dump);
                fwrite(&n1, 8, 1, m.dump);
                fwrite(&tf, 4, 1, m.dump);
            }
            const int next = argmax(logits, (int)m.hp.n_vocab);
            int second = next == 0 ? 1 : 0;
            for (int v = 0; v < (int)m.hp.n_vocab; v++)
                if (v != next && logits[v] > logits[second]) second = v;
            if (pos < n_prompt) t_prompt += dt;
            else t_gen += dt;
            if (pos >= n_prompt) n_done++;
            if (text) {
                if (pos >= n_prompt - 1 && next != (int)m.hp.eot && next != (int)m.hp.eos) {
                    print_token(&m, next);
                    fflush(stdout);
                }
            } else if (!quiet || pos >= n_prompt - 1) {
                printf("pos %d token %d -> argmax %d (%.3f) margin %.3f %.1f ms '", pos, tok, next, logits[next],
                       logits[next] - logits[second], dt * 1e3);
                print_token(&m, next);
                printf("'\n");
                fflush(stdout);
            }
            if (pos >= n_prompt - 1) {
                tok = next;
                if (tok == (int)m.hp.eot || tok == (int)m.hp.eos) break;
            }
        }
        if (text) printf("\n");
        fprintf(stderr, "prompt: %d tokens in %.2f s (%.1f t/s); generation: %d tokens, %.2f t/s\n", n_prompt, t_prompt,
                t_prompt > 0 ? n_prompt / t_prompt : 0.0, n_done, n_done > 0 && t_gen > 0 ? n_done / t_gen : 0.0);
        if (profile && n_done > 0) {
            PROCESS_MEMORY_COUNTERS pmc;
            K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
            fprintf(stderr, "page faults per generated token: %.0f, working set %.2f GB\n",
                    (double)(pmc.PageFaultCount - faults0) / n_done, pmc.WorkingSetSize / 1e9);
            model_profile_print(n_done);
        }
    }
    if (m.dump) fclose(m.dump);
    model_free(&m);
    pool_shutdown();
    return 0;
}
