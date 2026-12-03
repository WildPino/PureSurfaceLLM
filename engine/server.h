// OpenAI-compatible HTTP server (POST /v1/chat/completions with streaming, GET /v1/models, GET /health,
// POST /tokenize): Gemma 4 chat template with system prompt, thinking and tools; one request at a time; the KV cache of
// the last conversation is reused for the next request that starts the same way.
#pragma once
#include "gemma4.h"
#include "mtp.h"
#include "tokenizer.h"

typedef struct {
    const char *host;  // address to listen on (default 127.0.0.1)
    int port;
    const char *name;  // model id reported to clients
    int n_draft;       // MTP drafts per step (with d)
    int max_tokens;    // default completion limit
    const char *prefix_dir;  // --prefix-cache: folder for the KV states of long first turns (server.c), or NULL
} server_opts;

// Serves until the process is stopped. d may be NULL (no speculative decoding).
int server_run(model *m, mtp *d, const tokenizer *tk, const server_opts *o);
