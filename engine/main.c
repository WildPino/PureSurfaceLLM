// psl: PureSurface LLM engine, command line.
//
//   psl -m model.psw --tokens 2,105,2364 [-n 32] [-t 8] [--ctx 4096] [--dump out.bin] [--ref]
//
// Feeds the prompt tokens one by one, then generates n tokens greedily, printing each token with its timing.
// --ref uses the reference (dequantize + float) row kernels instead of the NEON ones.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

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
    // SentencePiece-style text: U+2581 is a space
    const char *s = m->tok_text[t];
    uint32_t n = m->tok_len[t];
    for (uint32_t i = 0; i < n; i++) {
        if (i + 2 < n && (uint8_t)s[i] == 0xE2 && (uint8_t)s[i + 1] == 0x96 && (uint8_t)s[i + 2] == 0x81) {
            putchar(' ');
            i += 2;
        } else {
            putchar(s[i]);
        }
    }
}

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[b]) b = i;
    return b;
}

int main(int argc, char **argv) {
    const char *path = NULL, *tokens = NULL, *dump_path = NULL;
    int n_gen = 0, threads = 8, ctx = 4096, ref = 0, quiet = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(a, "-m")) path = v, i++;
        else if (!strcmp(a, "--tokens")) tokens = v, i++;
        else if (!strcmp(a, "-n")) n_gen = atoi(v), i++;
        else if (!strcmp(a, "-t")) threads = atoi(v), i++;
        else if (!strcmp(a, "--ctx")) ctx = atoi(v), i++;
        else if (!strcmp(a, "--dump")) dump_path = v, i++;
        else if (!strcmp(a, "--ref")) ref = 1;
        else if (!strcmp(a, "-q")) quiet = 1;
        else {
            fprintf(stderr, "unknown argument %s\n", a);
            return 1;
        }
    }
    if (!path || !tokens) {
        fprintf(stderr, "usage: psl -m model.psw --tokens 2,105,... [-n gen] [-t threads] [--ctx n] [--dump f] [--ref]\n");
        return 1;
    }
    int prompt[8192], n_prompt = 0;
    for (const char *p = tokens; *p && n_prompt < 8192;) {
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
    if (dump_path) {
        m.dump = fopen(dump_path, "wb");
        if (!m.dump) {
            fprintf(stderr, "cannot open %s\n", dump_path);
            return 1;
        }
    }

    int tok = prompt[0];
    double t_prompt = 0, t_gen = 0;
    for (int pos = 0; pos < n_prompt + n_gen && pos < ctx; pos++) {
        if (pos < n_prompt) tok = prompt[pos];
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
        if (pos < n_prompt) t_prompt += dt;
        else t_gen += dt;
        if (!quiet || pos >= n_prompt - 1) {
            printf("pos %d token %d -> argmax %d (%.3f) %.1f ms '", pos, tok, next, logits[next], dt * 1e3);
            print_token(&m, next);
            printf("'\n");
            fflush(stdout);
        }
        if (pos >= n_prompt - 1) {
            tok = next;
            if (tok == (int)m.hp.eot || tok == (int)m.hp.eos) break;
        }
    }
    fprintf(stderr, "prompt: %d tokens in %.2f s; generation: %.2f t/s\n", n_prompt, t_prompt,
            n_gen > 0 && t_gen > 0 ? n_gen / t_gen : 0.0);
    if (m.dump) fclose(m.dump);
    model_free(&m);
    pool_shutdown();
    return 0;
}
