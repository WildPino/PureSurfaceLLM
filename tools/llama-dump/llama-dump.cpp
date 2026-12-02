// llama-dump: run the reference llama.cpp on a prompt, one token per decode call (the decode path our engine
// implements), and write every named F32 intermediate tensor to a binary file for layer-by-layer comparison.
//
//   llama-dump -m model.gguf -p "prompt" -o dump.bin [-t threads] [--filter substr] [--no-special] [--raw]
//   llama-dump -m model.gguf -p "prompt" --tokens      (print the token ids only)
//   llama-dump -m model.gguf -f prompt.txt --no-dump [--no-fa] [--tokens-out ids.txt]   (argmax per position only)
//
// By default the prompt is wrapped in the Gemma 4 chat template for one user turn; --raw uses it as is.
//
// Record format (little endian), repeated until EOF:
//   u32 name_len, char name[name_len], i32 pos, u32 n_dims, i64 ne[4], u64 n_floats, f32 data[n_floats]
// The last records of each position are "tokens" (the token id as a float) and "result_output" (the logits).

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct dump_state {
    FILE * f = nullptr;
    int pos = 0;
    std::string filter;
    std::vector<float> buf;
};

static bool wanted(const ggml_tensor * t, const dump_state & st) {
    if (t->type != GGML_TYPE_F32) {
        return false;
    }
    const char * n = t->name;
    if (n[0] == '\0' || strncmp(n, "node_", 5) == 0 || strncmp(n, "leaf_", 5) == 0 || strstr(n, " (") != nullptr) {
        return false;
    }
    return st.filter.empty() || strstr(n, st.filter.c_str()) != nullptr;
}

static void write_record(FILE * f, const char * name, int pos, const int64_t ne[4], int n_dims, const float * data, uint64_t n) {
    const uint32_t len = (uint32_t) strlen(name);
    fwrite(&len, 4, 1, f);
    fwrite(name, 1, len, f);
    fwrite(&pos, 4, 1, f);
    const uint32_t nd = (uint32_t) n_dims;
    fwrite(&nd, 4, 1, f);
    fwrite(ne, 8, 4, f);
    fwrite(&n, 8, 1, f);
    fwrite(data, 4, n, f);
}

static bool eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (dump_state *) user_data;
    if (ask) {
        return wanted(t, *st);
    }
    if (!wanted(t, *st) || !ggml_is_contiguous(t)) {
        return true;
    }
    const uint64_t n = (uint64_t) ggml_nelements(t);
    st->buf.resize(n);
    ggml_backend_tensor_get(t, st->buf.data(), 0, n * sizeof(float));
    write_record(st->f, t->name, st->pos, t->ne, ggml_n_dims(t), st->buf.data(), n);
    return true;
}

int main(int argc, char ** argv) {
    std::string model_path, prompt, out_path, filter, tokens_out, tokens_in;
    int threads = 6;
    bool tokens_only = false, raw = false, no_dump = false, no_fa = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "-m") model_path = next();
        else if (a == "-p") prompt = next();
        else if (a == "-f") {
            FILE * pf = fopen(next().c_str(), "rb");
            if (!pf) { fprintf(stderr, "cannot open prompt file\n"); return 1; }
            char buf[4096];
            size_t k;
            while ((k = fread(buf, 1, sizeof buf, pf)) > 0) prompt.append(buf, k);
            fclose(pf);
        }
        else if (a == "--no-dump") no_dump = true;
        else if (a == "--no-fa") no_fa = true;
        else if (a == "--tokens-out") tokens_out = next();
        else if (a == "--tokens-in") tokens_in = next();
        else if (a == "-o") out_path = next();
        else if (a == "-t") threads = atoi(next().c_str());
        else if (a == "--filter") filter = next();
        else if (a == "--tokens") tokens_only = true;
        else if (a == "--raw") raw = true;
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (model_path.empty() || (prompt.empty() && tokens_in.empty()) || (!tokens_only && !no_dump && out_path.empty())) {
        fprintf(stderr, "usage: llama-dump -m model.gguf (-p prompt | -f file | --tokens-in ids) (-o dump.bin | --no-dump | --tokens)"
                        " [-t n] [--filter s] [--raw] [--no-fa] [--tokens-out file]\n");
        return 1;
    }
    if (!raw && tokens_in.empty()) {
        prompt = "<|turn>user\n" + prompt + "<turn|>\n<|turn>model\n";
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    static ggml_backend_dev_t no_devices[] = { nullptr };  // CPU only, like -dev none
    mp.devices = no_devices;
    mp.n_gpu_layers = 0;
    mp.vocab_only = tokens_only;  // tokenizing needs the vocabulary only
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "failed to load %s\n", model_path.c_str()); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> toks;
    int n = 0;
    if (!tokens_in.empty()) {
        // comma-separated token ids, as written by --tokens-out or tools/g2_sequence.py
        FILE * tf = fopen(tokens_in.c_str(), "rb");
        if (!tf) { fprintf(stderr, "cannot open %s\n", tokens_in.c_str()); return 1; }
        int v;
        while (fscanf(tf, "%d", &v) == 1) {
            toks.push_back(v);
            fgetc(tf);  // the comma
        }
        fclose(tf);
        n = (int) toks.size();
    } else {
        toks.resize(prompt.size() + 16);
        n = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, true);
        if (n < 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
        toks.resize(n);
    }
    printf("tokens (%d):", n);
    for (auto t : toks) printf(" %d", t);
    printf("\n");
    if (!tokens_out.empty()) {
        FILE * tf = fopen(tokens_out.c_str(), "wb");
        for (int i = 0; i < n; i++) fprintf(tf, i ? ",%d" : "%d", toks[i]);
        fclose(tf);
    }
    if (tokens_only) { llama_model_free(model); return 0; }

    dump_state st;
    st.filter = filter;
    if (!no_dump) {
        st.f = fopen(out_path.c_str(), "wb");
        if (!st.f) { fprintf(stderr, "cannot open %s\n", out_path.c_str()); return 1; }
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 8192;
    if (no_fa) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.n_batch = 1;
    cp.n_ubatch = 1;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.op_offload = false;
    cp.no_perf = true;
    if (!no_dump) {
        cp.cb_eval = eval_cb;
        cp.cb_eval_user_data = &st;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }

    const int n_vocab = llama_vocab_n_tokens(vocab);
    for (int i = 0; i < n; i++) {
        st.pos = i;
        llama_token tok = toks[i];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        llama_batch b = llama_batch_get_one(&tok, 1);
#pragma clang diagnostic pop
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at %d\n", i); return 1; }
        const float * logits = llama_get_logits_ith(ctx, -1);
        int best = 0, second = -1;
        for (int v = 1; v < n_vocab; v++) if (logits[v] > logits[best]) best = v;
        for (int v = 0; v < n_vocab; v++) if (v != best && (second < 0 || logits[v] > logits[second])) second = v;
        char piece[64] = {0};
        llama_token_to_piece(vocab, best, piece, sizeof(piece) - 1, 0, true);
        printf("pos %d token %d -> argmax %d (%.3f) margin %.3f '%s'\n", i, tok, best, logits[best],
               logits[best] - logits[second], piece);
        if (st.f) {
            const float tf = (float) tok;
            const int64_t one[4] = {1, 1, 1, 1};
            write_record(st.f, "tokens", i, one, 1, &tf, 1);
        }
        fflush(stdout);
    }
    if (st.f) fclose(st.f);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
