// psl: PureSurface LLM engine, command line.
//
//   psl -m model.psw (--tokens 2,105,2364 | --tokens-file ids.txt) [-n 32] [-t 8] [--ctx 4096] [--dump out.bin] [--ref]
//
// Feeds the prompt tokens one by one, then generates n tokens greedily, printing each token with its timing.
// --prefetch asks Windows to page in the selected experts right after the router.
// --lock pins the always-read weights in RAM.
// --warm touches every page of the model once before running.
// -r N runs the whole prompt + generation N times in the same process (warm measurements, as llama-bench does).
// --batch B feeds the prompt in batches of B tokens (default PSL_MAX_BATCH, 1 with --dump); --batch-check uses
// batches of PSL_MAX_LOGITS and prints every position, to compare the batched path with the one-token path.
// --mtp head.psw drafts up to --draft K tokens per step with the MTP head and verifies them in one batched target
// forward pass (greedy: the output is the target's own greedy sequence). --p-min P stops drafting at the first draft
// token whose probability under the head is below P (default 0.85; 0 always drafts K); --mtp-log prints those
// probabilities and the accepted count of every step. --verify-bench times, after generation, batched forward passes of 1 .. PSL_MAX_LOGITS generated tokens
// (the cost of verifying 0 .. PSL_MAX_LOGITS - 1 drafts). With --ab the repetitions (-r) alternate between plain
// decoding and MTP, so that both are measured in the same thermal state. --draft-vocab ids.txt [--draft-n N] restricts
// the drafts to the first N token ids of the file (FR-Spec, tools/draft_vocab.py); the output does not change.
// --ids-out f writes the generated token ids of the last repetition, one per line.
// --stats f writes the expert inputs and expert choices of every layer of the batched passes (model_set_stats), for
// offline quantization (tools/quant_study).
// --ab-batch B2: the odd repetitions feed the prompt in batches of B2 instead of --batch (prefill A/B in one process).
// --no-gemm keeps the row kernels for batches of 5 tokens or more (the SMMLA GEMM is the default there).
// --no-tile8 keeps the GEMM on 4-token tiles (A/B tests of the 8-token tiles).
// --ab-tile8: the odd repetitions use the 4-token GEMM tiles (A/B in one process).
// --att-check runs the batched prefill attention both by tiles and one token at a time and prints the difference.
// --ab-att: the odd repetitions run the prefill attention one token at a time instead of by tiles of tokens.
// --text prints only the generated text (statistics go to stderr).
// --bench measures the kernel throughput per weight type instead.
// --kv q8 (default) keeps the KV cache in 8 bits (llama.cpp's q8_0: int8 values, one f16 scale per 32); --kv f16
// keeps it in f16.
// --prompt-cache FILE reuses the KV state saved in FILE for a prompt that starts the same way (prefilling only the
// rest), and saves the state after the prompt into FILE.
// --serve PORT runs an OpenAI-compatible HTTP server instead (POST /v1/chat/completions; --host ADDR, default
// 127.0.0.1; --name for the model id; -n is the default completion limit; --tok the tokenizer file, default the model
// path with .tok; --prefix-cache DIR keeps the KV state at the end of long first turns, e.g. an agent's system prompt
// and tools, in DIR and reloads it for later requests that start the same way).
// --no-att-multi runs the attention of MTP verification batches one token at a time (A/B tests).
// --no-qk-mmla computes the global layers' 8-bit attention scores with SDOT instead of SMMLA (A/B tests).
// --att-bench times the one-token attention on a sliding-window and a global layer at several cache depths (use --ctx).
// --ref uses the reference (dequantize + float) row kernels instead of the NEON ones.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <arm_neon.h>
#include <psapi.h>

#include "bench.h"
#include "kernels.h"
#include "gemma4.h"
#include "tokenizer.h"
#include "server.h"
#include "mtp.h"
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

// the tokenizer next to the model: model.psw -> model.tok
static const char *default_tok_path(const char *model_path) {
    static char buf[1024];
    snprintf(buf, sizeof buf, "%s", model_path ? model_path : "");
    char *dot = strrchr(buf, '.');
    if (dot && !strcmp(dot, ".psw")) strcpy(dot, ".tok");
    return buf;
}

// --tokenize FILE: the file's text as token ids (BOS first, control tokens parsed), comma-separated on stdout
static int run_tokenize(const char *tok_path, const char *text_path) {
    tokenizer t;
    if (tok_load(&t, tok_path) != 0) {
        fprintf(stderr, "cannot load the tokenizer %s\n", tok_path);
        return 1;
    }
    FILE *f = fopen(text_path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", text_path);
        return 1;
    }
    _fseeki64(f, 0, SEEK_END);
    const size_t n = (size_t)_ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
    char *text = (char *)malloc(n + 1);
    const size_t got = fread(text, 1, n, f);
    fclose(f);
    int *ids = (int *)malloc(sizeof(int) * (n + 2));
    ids[0] = t.bos;
    const double t0 = now_s();
    const int k = tok_encode(&t, text, got, 1, ids + 1, (int)n + 1);
    fprintf(stderr, "%d tokens from %zu bytes in %.3f s\n", k + 1, got, now_s() - t0);
    for (int i = 0; i <= k; i++) printf(i ? ",%d" : "%d", ids[i]);
    printf("\n");
    free(ids);
    free(text);
    tok_free(&t);
    return 0;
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
    // the maximum with NEON, then the first index that holds it (same result as a scalar scan)
    int i = 0;
    float mx = x[0];
    if (n >= 16) {
        float32x4_t m0 = vld1q_f32(x), m1 = m0, m2 = m0, m3 = m0;
        for (; i + 16 <= n; i += 16) {
            m0 = vmaxq_f32(m0, vld1q_f32(x + i));
            m1 = vmaxq_f32(m1, vld1q_f32(x + i + 4));
            m2 = vmaxq_f32(m2, vld1q_f32(x + i + 8));
            m3 = vmaxq_f32(m3, vld1q_f32(x + i + 12));
        }
        mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    }
    for (; i < n; i++) mx = x[i] > mx ? x[i] : mx;
    for (i = 0; i < n; i++)
        if (x[i] == mx) return i;
    return 0;
}

// e^x for x <= 0, about 1e-6 relative error (degree-5 polynomial for 2^f, f in [-0.5, 0.5])
static inline float32x4_t exp_neg(float32x4_t x) {
    const float32x4_t t = vmulq_n_f32(vmaxq_f32(x, vdupq_n_f32(-87.f)), 1.44269504f);
    const float32x4_t n = vrndnq_f32(t), f = vsubq_f32(t, n);
    float32x4_t p = vdupq_n_f32(1.3333558e-3f);
    p = vfmaq_f32(vdupq_n_f32(9.6181291e-3f), p, f);
    p = vfmaq_f32(vdupq_n_f32(5.5504109e-2f), p, f);
    p = vfmaq_f32(vdupq_n_f32(2.4022651e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(6.9314718e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, f);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}

// softmax probability of x[top], the largest value
static float top_prob(const float *x, int n, int top) {
    const float32x4_t mx = vdupq_n_f32(x[top]);
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vaddq_f32(s0, exp_neg(vsubq_f32(vld1q_f32(x + i), mx)));
        s1 = vaddq_f32(s1, exp_neg(vsubq_f32(vld1q_f32(x + i + 4), mx)));
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; i++) sum += expf(x[i] - x[top]);
    return 1.0f / sum;
}

// Handles the logits at position p (input token `in`): optional dump record, the printed line or text, and the next
// input token once the prompt is consumed. Returns 1 when generation should stop.
static int on_logits(model *m, int p, int in, const float *logits, double dt, int n_prompt, int text, int quiet,
                     int *tok) {
    if (m->dump) {
        const float tf = (float)in;
        const uint32_t len = 6, nd = 1;
        const int64_t ne[4] = {1, 1, 1, 1};
        const uint64_t n1 = 1;
        fwrite(&len, 4, 1, m->dump);
        fwrite("tokens", 1, 6, m->dump);
        fwrite(&p, 4, 1, m->dump);
        fwrite(&nd, 4, 1, m->dump);
        fwrite(ne, 8, 4, m->dump);
        fwrite(&n1, 8, 1, m->dump);
        fwrite(&tf, 4, 1, m->dump);
    }
    const int next = argmax(logits, (int)m->hp.n_vocab);
    if (text) {
        if (p >= n_prompt - 1 && next != (int)m->hp.eot && next != (int)m->hp.eos) {
            print_token(m, next);
            fflush(stdout);
        }
    } else if (!quiet || p >= n_prompt - 1) {
        int second = next == 0 ? 1 : 0;
        for (int v = 0; v < (int)m->hp.n_vocab; v++)
            if (v != next && logits[v] > logits[second]) second = v;
        printf("pos %d token %d -> argmax %d (%.3f) margin %.3f %.1f ms '", p, in, next, logits[next],
               logits[next] - logits[second], dt * 1e3);
        print_token(m, next);
        printf("'\n");
        fflush(stdout);
    }
    if (p >= n_prompt - 1) {
        *tok = next;
        return next == (int)m->hp.eot || next == (int)m->hp.eos;
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *path = NULL, *tokens = NULL, *dump_path = NULL, *mtp_path = NULL, *vocab_path = NULL, *ids_out = NULL,
               *prompt_cache = NULL, *prefix_dir = NULL, *tok_path = NULL, *tokenize_path = NULL, *host = NULL,
               *name = NULL, *stats_path = NULL;
    int serve_port = 0;
    int n_gen = 0, threads = 10, ctx = 4096, ref = 0, quiet = 0, bench = 0, text = 0, n_done = 0, lock = 0, prefetch = 0, profile = 0,
        warm = 0, reps = 1, batch = 0, batch_check = 0, n_draft = 3, mtp_log = 0, verify_bench = 0, ab = 0, draft_n = 0, ab_batch = 0, ab_tile8 = 0, ab_att = 0;
    float p_min = 0.85f;  // P3.2: K = 3, P = 0.85 is the fastest setting measured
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
        else if (!strcmp(a, "--kv")) model_set_kv_q8(!strcmp(v, "q8")), i++;
        else if (!strcmp(a, "--dump")) dump_path = v, i++;
        else if (!strcmp(a, "--stats")) stats_path = v, i++;
        else if (!strcmp(a, "--ref")) ref = 1;
        else if (!strcmp(a, "-q")) quiet = 1;
        else if (!strcmp(a, "--bench")) bench = 1;
        else if (!strcmp(a, "--text")) text = 1;
        else if (!strcmp(a, "--lock")) lock = 1;
        else if (!strcmp(a, "--prefetch")) prefetch = 1;
        else if (!strcmp(a, "--profile")) profile = 1, matvec_stats(1), model_profile_faults(1);
        else if (!strcmp(a, "--warm")) warm = 1;
        else if (!strcmp(a, "-r")) reps = atoi(v), i++;
        else if (!strcmp(a, "--batch")) batch = atoi(v), i++;
        else if (!strcmp(a, "--ab-batch")) ab_batch = atoi(v), i++;
        else if (!strcmp(a, "--ab-tile8")) ab_tile8 = 1;
        else if (!strcmp(a, "--ab-att")) ab_att = 1;
        else if (!strcmp(a, "--att-check")) model_set_tiled_attention(2);
        else if (!strcmp(a, "--mtp")) mtp_path = v, i++;
        else if (!strcmp(a, "--draft")) n_draft = atoi(v), i++;
        else if (!strcmp(a, "--p-min")) p_min = (float)atof(v), i++;
        else if (!strcmp(a, "--mtp-log")) mtp_log = 1;
        else if (!strcmp(a, "--verify-bench")) verify_bench = 1;
        else if (!strcmp(a, "--ab")) ab = 1;
        else if (!strcmp(a, "--draft-vocab")) vocab_path = v, i++;
        else if (!strcmp(a, "--draft-n")) draft_n = atoi(v), i++;
        else if (!strcmp(a, "--ids-out")) ids_out = v, i++;
        else if (!strcmp(a, "--prompt-cache")) prompt_cache = v, i++;
        else if (!strcmp(a, "--prefix-cache")) prefix_dir = v, i++;
        else if (!strcmp(a, "--tok")) tok_path = v, i++;
        else if (!strcmp(a, "--tokenize")) tokenize_path = v, i++;
        else if (!strcmp(a, "--serve")) serve_port = atoi(v), i++;
        else if (!strcmp(a, "--host")) host = v, i++;
        else if (!strcmp(a, "--name")) name = v, i++;
        else if (!strcmp(a, "--no-gemm")) kernel_set_gemm(0);
        else if (!strcmp(a, "--no-tile8")) kernel_set_tile8(0);
        else if (!strcmp(a, "--no-qk-mmla")) model_set_qk_mmla(0);
        else if (!strcmp(a, "--no-att-multi")) model_set_att_multi(0);
        else if (!strcmp(a, "--gemm-check")) bench = 2;
        else if (!strcmp(a, "--gemm-bench")) bench = 3;
        else if (!strcmp(a, "--peak-bench")) bench = 4;
        else if (!strcmp(a, "--att-bench")) bench = 5;
        else if (!strcmp(a, "--batch-check")) batch = PSL_MAX_LOGITS, batch_check = 1;
        else {
            fprintf(stderr, "unknown argument %s\n", a);
            return 1;
        }
    }
    if (tokenize_path) return run_tokenize(tok_path ? tok_path : default_tok_path(path), tokenize_path);
    if (!path || (!tokens && !bench && !serve_port)) {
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

    if (batch == 0) batch = dump_path ? 1 : PSL_MAX_BATCH;  // the dump records come from the one-token path
    pool_init(threads);
    matvec_set_mode(ref ? 0 : 1);
    model m;
    double t0 = now_s();
    if (model_load(&m, path, ctx) != 0) return 1;
    fprintf(stderr, "loaded %s in %.2f s (%u layers, %u experts, %d threads, %s kernels)\n", path, now_s() - t0,
            m.hp.n_layer, m.hp.n_expert, threads, ref ? "reference" : "NEON");
    m.prefetch = prefetch;
    m.no_softcap = text && !dump_path;  // --text only needs the argmax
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
    static mtp d;
    if (mtp_path) {
        if (mtp_load(&d, mtp_path, &m) != 0) return 1;
        if (n_draft > PSL_MAX_LOGITS - 1) n_draft = PSL_MAX_LOGITS - 1;
        if (vocab_path) {
            FILE *vf = fopen(vocab_path, "r");
            if (!vf) {
                fprintf(stderr, "cannot open %s\n", vocab_path);
                return 1;
            }
            int *ids = (int *)malloc(sizeof(int) * d.hp.n_vocab), n = 0;
            while (n < (int)d.hp.n_vocab && (draft_n <= 0 || n < draft_n) && fscanf(vf, "%d", &ids[n]) == 1) n++;
            fclose(vf);
            if (mtp_set_vocab(&d, ids, n) != 0) {
                fprintf(stderr, "bad draft vocabulary %s\n", vocab_path);
                return 1;
            }
            free(ids);
            fprintf(stderr, "draft vocabulary: %d tokens\n", n);
        }
        fprintf(stderr, "MTP head %s, %d drafts per step\n", mtp_path, n_draft);
    }
    static float h_tgt[8192], h_dft[8192];
    if (serve_port) {
        static tokenizer tk;
        const char *tp = tok_path ? tok_path : default_tok_path(path);
        if (tok_load(&tk, tp) != 0) {
            fprintf(stderr, "cannot load the tokenizer %s (make it with tools/tok_export.py)\n", tp);
            return 1;
        }
        const char *base = path;  // the model id: the file name without its extension
        for (const char *c = path; *c; c++)
            if (*c == '\\' || *c == '/') base = c + 1;
        static char model_name[256];
        snprintf(model_name, sizeof model_name, "%s", name ? name : base);
        char *dot = strrchr(model_name, '.');
        if (!name && dot) *dot = 0;
        const server_opts so = {host, serve_port, model_name, n_draft, n_gen > 0 ? n_gen : 4096, prefix_dir};
        return server_run(&m, mtp_path ? &d : NULL, &tk, &so);
    }
    if (bench) {
        if (bench == 2) run_gemm_check(&m);
        else if (bench == 3) run_gemm_bench(&m);
        else if (bench == 4) run_peak_bench();
        else if (bench == 5) {
            run_att_bench(&m);
            for (int d = 1024; d <= ctx; d *= 2) run_att_bench_all(&m, d);
        }
        else run_kernel_bench(&m, 5);
        model_free(&m);
        pool_shutdown();
        return 0;
    }
    FILE *stats = NULL;
    if (stats_path) {
        stats = fopen(stats_path, "wb");
        if (!stats) {
            fprintf(stderr, "cannot open %s\n", stats_path);
            return 1;
        }
        model_set_stats(stats);
    }
    if (dump_path) {
        m.dump = fopen(dump_path, "wb");
        if (!m.dump) {
            fprintf(stderr, "cannot open %s\n", dump_path);
            return 1;
        }
    }

    static int hist[65536 + PSL_MAX_LOGITS];  // the input token of every position
    for (int rep = 0; rep < reps; rep++) {
        const int use_mtp = mtp_path && (!ab || rep % 2 == 1);  // --ab: plain and MTP runs alternate
        n_done = 0;
        model_profile_reset();
        int tok = prompt[0];
        double t_prompt = 0, t_gen = 0;
        DWORD faults0 = 0, faults_p = 0;
        {
            PROCESS_MEMORY_COUNTERS pmc;
            K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
            faults_p = pmc.PageFaultCount;
        }
        int stop = 0, n_steps = 0, n_drafted = 0, n_accepted = 0;
        double t_draft = 0, t_verify = 0, t_gen0 = 0;
        int pos = 0, n_cached = 0;
        if (prompt_cache) {  // continue from the saved KV state of a prompt that starts the same way
            t0 = now_s();
            n_cached = model_state_load(&m, prompt_cache, prompt, n_prompt);
            if (n_cached < 0) {
                fprintf(stderr, "cannot read %s\n", prompt_cache);
                n_cached = 0;
            }
            for (int p = 0; p < n_cached; p++) hist[p] = prompt[p];
            pos = n_cached;
            t_prompt += now_s() - t0;
            fprintf(stderr, "prompt cache %s: %d of %d prompt tokens reused, loaded in %.2f s\n", prompt_cache,
                    n_cached, n_prompt, now_s() - t0);
        }
        for (; pos < n_prompt + n_gen && pos < ctx && !stop;) {
            // prompt tokens go in chunks of `batch`; --batch-check takes chunks of PSL_MAX_LOGITS with every logit
            int c = 1, all = 0;
            const int bsz = ab_batch && rep % 2 ? ab_batch : batch;  // --ab-batch: odd repetitions use the other size
            if (ab_tile8) kernel_set_tile8(rep % 2 == 0);  // --ab-tile8: odd repetitions use the 4-token tiles
            if (ab_att) model_set_tiled_attention(rep % 2 == 0);  // --ab-att: odd repetitions, one token at a time
            if (bsz > 1 && pos < n_prompt) {
                c = n_prompt - pos < bsz ? n_prompt - pos : bsz;
                if (c > ctx - pos) c = ctx - pos;
                if (batch_check) {
                    if (c > PSL_MAX_LOGITS) c = PSL_MAX_LOGITS;
                    all = 1;
                }
            }
            if (pos < n_prompt) tok = prompt[pos];
            if (pos == n_prompt) {
                if (prompt_cache && n_cached < n_prompt - 1) {  // something new to save
                    t0 = now_s();
                    if (model_state_save(&m, prompt_cache, prompt, n_prompt) != 0)
                        fprintf(stderr, "cannot write %s\n", prompt_cache);
                    else
                        fprintf(stderr, "prompt cache %s: saved %d positions in %.2f s\n", prompt_cache, n_prompt,
                                now_s() - t0);
                }
                if (profile) {
                    fprintf(stderr, "prompt ");
                    model_profile_print(n_prompt);
                }
                model_profile_reset();  // from here the profile covers generation
                PROCESS_MEMORY_COUNTERS pmc;
                K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
                faults0 = pmc.PageFaultCount;
                if (profile)
                    fprintf(stderr, "prompt page faults: %lu (%.1f per token), working set %.2f GB\n",
                            (unsigned long)(faults0 - faults_p), (double)(faults0 - faults_p) / n_prompt,
                            pmc.WorkingSetSize / 1e9);
                t_gen0 = now_s();  // generation is timed on the wall clock, host work included
            }
            if (use_mtp && pos >= n_prompt) {
                // draft K tokens after tok with the head, then verify tok + drafts in one batch
                int K = n_draft, seq[PSL_MAX_LOGITS];
                if (K > n_prompt + n_gen - pos - 1) K = n_prompt + n_gen - pos - 1;
                if (K > ctx - pos - 1) K = ctx - pos - 1;
                if (K < 0) K = 0;
                seq[0] = tok;
                t0 = now_s();
                const float *hin = h_tgt;
                float pd[PSL_MAX_LOGITS];
                for (int i = 0; i < K; i++) {
                    const float *lg = mtp_step(&d, &m, seq[i], pos, hin, h_dft);
                    const int best = argmax(lg, d.n_out);
                    seq[i + 1] = mtp_token(&d, best);
                    hin = h_dft;
                    if (p_min > 0 || mtp_log) {
                        pd[i] = top_prob(lg, d.n_out, best);
                        if (pd[i] < p_min) {
                            K = i;
                            break;
                        }
                    }
                }
                const double t1 = now_s();
                const float *logits = model_forward_batch(&m, seq, K + 1, pos, 1);
                const double dt = now_s() - t0;
                t_draft += t1 - t0;
                t_verify += dt - (t1 - t0);
                int j = 0;
                for (;; j++) {
                    stop = on_logits(&m, pos + j, seq[j], logits + (size_t)j * m.hp.n_vocab, dt / (K + 1), n_prompt,
                                     text, quiet, &tok);
                    n_done++;
                    if (stop || j == K || tok != seq[j + 1]) break;
                }
                for (int i = 0; i <= j && pos + i < 65536; i++) hist[pos + i] = seq[i];
                if (mtp_log) {
                    fprintf(stderr, "mtp step %d accepted %d p", K, j);
                    for (int i = 0; i < K; i++) fprintf(stderr, " %.3f", pd[i]);
                    fprintf(stderr, "\n");
                }
                n_steps++;
                n_drafted += K;
                n_accepted += j;
                memcpy(h_tgt, model_hidden(&m, j), sizeof(float) * m.hp.n_embd);
                pos += j + 1;
                continue;
            }
            t0 = now_s();
            const float *logits = c == 1 && !all ? model_forward(&m, tok, pos)
                                                 : model_forward_batch(&m, prompt + pos, c, pos, all);
            const double dt = now_s() - t0;
            if (pos < n_prompt) t_prompt += dt;
            else n_done++;
            for (int i = all ? 0 : c - 1; i < c && !stop; i++) {
                const int p = pos + i, in = p < n_prompt ? prompt[p] : tok;
                const float *lg = all ? logits + (size_t)i * m.hp.n_vocab : logits;
                stop = on_logits(&m, p, in, lg, c == 1 ? dt : dt / c, n_prompt, text, quiet, &tok);
                if (p < 65536) hist[p] = in;
            }
            if (mtp_path && pos + c == n_prompt)  // the head's first input state: the last prompt position
                memcpy(h_tgt, model_hidden(&m, all ? c - 1 : 0), sizeof(float) * m.hp.n_embd);
            pos += c;
        }
        if (n_done > 0) t_gen = now_s() - t_gen0;
        if (verify_bench && n_done >= 32 + PSL_MAX_LOGITS) {
            // batch sizes interleaved, over 16 start positions, 3 rounds: the thermal state is shared by all sizes
            double tv[PSL_MAX_LOGITS + 1] = {0};
            for (int round = 0; round < 3; round++)
                for (int s = 0; s < 16; s++)
                    for (int nb = 1; nb <= PSL_MAX_LOGITS; nb++) {
                        const int start = n_prompt + 2 * s;
                        t0 = now_s();
                        model_forward_batch(&m, hist + start, nb, start, 1);
                        tv[nb] += now_s() - t0;
                    }
            fprintf(stderr, "verification cost (ms) by batch size:");
            for (int nb = 1; nb <= PSL_MAX_LOGITS; nb++) fprintf(stderr, " %d: %.1f", nb, tv[nb] * 1e3 / 48);
            fprintf(stderr, "\n");
            if (profile)  // where the time goes, per batch size
                for (int nb = 1; nb <= 4; nb++) {
                    model_profile_reset();
                    for (int s = 0; s < 16; s++)
                        model_forward_batch(&m, hist + n_prompt + 2 * s, nb, n_prompt + 2 * s, 1);
                    fprintf(stderr, "batch of %d, ", nb);
                    model_profile_print(16);
                }
        }
        if (text) printf("\n");
        if (ids_out && rep == reps - 1) {  // generated ids: the inputs after the prompt, then the last token
            FILE *f = fopen(ids_out, "w");
            if (f) {
                for (int p = n_prompt; p < pos && p < 65536; p++) fprintf(f, "%d\n", hist[p]);
                fprintf(f, "%d\n", tok);
                fclose(f);
            }
        }
        fprintf(stderr, "prompt: %d tokens in %.2f s (%.1f t/s); generation: %d tokens, %.2f t/s\n", n_prompt, t_prompt,
                t_prompt > 0 ? n_prompt / t_prompt : 0.0, n_done, n_done > 0 && t_gen > 0 ? n_done / t_gen : 0.0);
        if (mtp_path && n_steps > 0)
            fprintf(stderr, "MTP: %d steps, %d drafted, %d accepted (%.1f%%), %.2f tokens per step, drafting %.1f ms "
                            "per step, verification %.1f ms per step\n",
                    n_steps, n_drafted, n_accepted, 100.0 * n_accepted / (n_drafted ? n_drafted : 1),
                    (double)n_done / n_steps, t_draft * 1e3 / n_steps, t_verify * 1e3 / n_steps);
        if (profile && n_done > 0) {
            PROCESS_MEMORY_COUNTERS pmc;
            K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
            fprintf(stderr, "page faults per generated token: %.0f, working set %.2f GB\n",
                    (double)(pmc.PageFaultCount - faults0) / n_done, pmc.WorkingSetSize / 1e9);
            model_profile_print(n_done);
        }
    }
    if (m.dump) fclose(m.dump);
    if (stats) fclose(stats);
    if (mtp_path) mtp_free(&d);
    model_free(&m);
    pool_shutdown();
    return 0;
}
