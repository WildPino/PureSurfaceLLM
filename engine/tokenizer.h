// Gemma 4 tokenizer (SentencePiece-style BPE), the same output as llama.cpp's "gemma4" tokenizer. Reads the file made
// by tools/tok_export.py from the GGUF.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int n_vocab, n_merges, bos, eos;
    const char **text;  // token text (UTF-8, U+2581 for spaces, <0xNN> for byte tokens)
    uint32_t *len;
    uint8_t *type;      // 1 normal, 3 control, 4 user-defined, 6 byte
    uint32_t *tab, tab_mask;  // text -> id, open addressing (id + 1, 0 = empty)
    uint64_t *mkey;           // (left id, right id) -> merge rank and merged id, open addressing
    int32_t *mrank, *mres;
    uint32_t m_mask;
    int *special, n_special;  // control and user-defined tokens, longest text first (matched in raw text)
    int byte_tok[256];        // <0xNN> tokens
    char *blob;
} tokenizer;

int tok_load(tokenizer *t, const char *path);
void tok_free(tokenizer *t);
// The id of a token text, or -1.
int tok_find(const tokenizer *t, const char *s, size_t n);
// Tokenizes text[0 .. n) into out (at most cap ids; no BOS added), returns the count or -1 if cap is too small. With
// parse_special, the texts of control tokens in the input become those tokens (as llama.cpp does for templated chat);
// user-defined tokens always do.
int tok_encode(const tokenizer *t, const char *text, size_t n, int parse_special, int *out, int cap);
// The bytes a token stands for (spaces for U+2581, the raw byte of a byte token, control tokens as their text):
// writes at most cap bytes to buf and returns how many.
int tok_piece(const tokenizer *t, int id, char *buf, int cap);
