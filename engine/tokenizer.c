// Gemma 4 tokenizer: special tokens split out first (optional), spaces escaped to U+2581, the text cut at newline
// runs, then BPE merges by rank inside each piece, starting from UTF-8 characters; characters left outside the
// vocabulary become their <0xNN> byte tokens. This is llama.cpp's "gemma4" path (src/llama-vocab.cpp).
#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t hash_bytes(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ull;  // FNV-1a
    for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 1099511628211ull;
    return h;
}

static uint64_t hash_pair(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    return k;
}

int tok_find(const tokenizer *t, const char *s, size_t n) {
    for (uint32_t i = (uint32_t)hash_bytes(s, n) & t->tab_mask;; i = (i + 1) & t->tab_mask) {
        const uint32_t e = t->tab[i];
        if (!e) return -1;
        const int id = (int)e - 1;
        if (t->len[id] == n && !memcmp(t->text[id], s, n)) return id;
    }
}

// merge rank of the pair (a, b), and the merged token; -1 if they do not merge
static int merge_find(const tokenizer *t, int a, int b, int *res) {
    const uint64_t key = (uint64_t)(uint32_t)a << 32 | (uint32_t)b;
    for (uint32_t i = (uint32_t)hash_pair(key) & t->m_mask;; i = (i + 1) & t->m_mask) {
        if (t->mkey[i] == UINT64_MAX) return -1;
        if (t->mkey[i] == key) {
            *res = t->mres[i];
            return t->mrank[i];
        }
    }
}

int tok_load(tokenizer *t, const char *path) {
    memset(t, 0, sizeof *t);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    _fseeki64(f, 0, SEEK_END);
    const long long size = _ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
    t->blob = (char *)malloc((size_t)size);
    const int ok = t->blob && fread(t->blob, 1, (size_t)size, f) == (size_t)size;
    fclose(f);
    if (!ok || size < 24 || memcmp(t->blob, "PSLTOK01", 8)) return -1;
    const char *p = t->blob + 8, *end = t->blob + size;
    uint32_t hdr[4];
    memcpy(hdr, p, 16);
    p += 16;
    t->n_vocab = (int)hdr[0], t->n_merges = (int)hdr[1], t->bos = (int)hdr[2], t->eos = (int)hdr[3];
    t->text = (const char **)malloc(sizeof(char *) * t->n_vocab);
    t->len = (uint32_t *)malloc(sizeof(uint32_t) * t->n_vocab);
    t->type = (uint8_t *)malloc(t->n_vocab);
    t->special = (int *)malloc(sizeof(int) * t->n_vocab);
    uint32_t cap = 1;
    while (cap < 2u * (uint32_t)t->n_vocab) cap <<= 1;
    t->tab = (uint32_t *)calloc(cap, sizeof(uint32_t));
    t->tab_mask = cap - 1;
    if (!t->text || !t->len || !t->type || !t->special || !t->tab) return -1;
    for (int i = 0; i < 256; i++) t->byte_tok[i] = -1;
    for (int i = 0; i < t->n_vocab; i++) {
        if (p + 5 > end) return -1;
        t->type[i] = (uint8_t)p[0];
        memcpy(&t->len[i], p + 1, 4);
        t->text[i] = p + 5;
        p += 5 + t->len[i];
        if (p > end) return -1;
        if (tok_find(t, t->text[i], t->len[i]) < 0) {  // the first of duplicate texts wins
            uint32_t h = (uint32_t)hash_bytes(t->text[i], t->len[i]) & t->tab_mask;
            while (t->tab[h]) h = (h + 1) & t->tab_mask;
            t->tab[h] = (uint32_t)i + 1;
        }
        // llama.cpp also makes the end-of-generation tokens control tokens (Gemma 4's <eos> is stored as normal)
        if (i == t->eos || (t->len[i] == 5 && !memcmp(t->text[i], "<eos>", 5))) t->type[i] = 3;
        if (t->type[i] == 3 || t->type[i] == 4) t->special[t->n_special++] = i;
        if (t->type[i] == 6 && t->len[i] == 6) t->byte_tok[strtol(t->text[i] + 3, NULL, 16) & 255] = i;
    }
    for (int i = 1; i < t->n_special; i++)  // longest text first (insertion sort: a few dozen tokens)
        for (int j = i; j > 0 && t->len[t->special[j]] > t->len[t->special[j - 1]]; j--) {
            const int x = t->special[j];
            t->special[j] = t->special[j - 1], t->special[j - 1] = x;
        }
    cap = 1;
    while (cap < 2u * (uint32_t)t->n_merges) cap <<= 1;
    t->mkey = (uint64_t *)malloc(sizeof(uint64_t) * cap);
    t->mrank = (int32_t *)malloc(sizeof(int32_t) * cap);
    t->mres = (int32_t *)malloc(sizeof(int32_t) * cap);
    if (!t->mkey || !t->mrank || !t->mres || p + (size_t)t->n_merges * 8 > end) return -1;
    memset(t->mkey, 0xff, sizeof(uint64_t) * cap);
    t->m_mask = cap - 1;
    for (int r = 0; r < t->n_merges; r++, p += 8) {
        uint32_t ab[2];
        memcpy(ab, p, 8);
        if (ab[0] >= (uint32_t)t->n_vocab || ab[1] >= (uint32_t)t->n_vocab) return -1;
        char buf[1024];
        const uint32_t la = t->len[ab[0]], lb = t->len[ab[1]];
        if (la + lb > sizeof buf) continue;
        memcpy(buf, t->text[ab[0]], la);
        memcpy(buf + la, t->text[ab[1]], lb);
        const int res = tok_find(t, buf, la + lb);
        if (res < 0) continue;
        const uint64_t key = (uint64_t)ab[0] << 32 | ab[1];
        uint32_t h = (uint32_t)hash_pair(key) & t->m_mask;
        while (t->mkey[h] != UINT64_MAX && t->mkey[h] != key) h = (h + 1) & t->m_mask;
        if (t->mkey[h] == key) continue;  // the first rank of a repeated pair wins
        t->mkey[h] = key, t->mrank[h] = r, t->mres[h] = res;
    }
    return 0;
}

void tok_free(tokenizer *t) {
    free(t->blob);
    free((void *)t->text);
    free(t->len);
    free(t->type);
    free(t->special);
    free(t->tab);
    free(t->mkey);
    free(t->mrank);
    free(t->mres);
    memset(t, 0, sizeof *t);
}

// --- BPE inside one piece of text

typedef struct {
    int id, prev, next;  // id -1: a character outside the vocabulary (never merges)
    int off, n;          // bytes of the piece it covers; n == 0 once merged into its left neighbour
} sym;

typedef struct {
    int rank, left, right, lid, rid, res;
} bigram;

typedef struct {
    sym *s;
    bigram *h;
    int ns, nh, cap_s, cap_h;
} bpe_work;

static int bigram_less(const bigram *a, const bigram *b) {  // lower rank first, then the leftmost
    return a->rank < b->rank || (a->rank == b->rank && a->left < b->left);
}

static void heap_push(bpe_work *w, bigram b) {
    if (w->nh == w->cap_h) {
        w->cap_h = w->cap_h ? 2 * w->cap_h : 256;
        w->h = (bigram *)realloc(w->h, sizeof(bigram) * w->cap_h);
    }
    int i = w->nh++;
    while (i > 0 && bigram_less(&b, &w->h[(i - 1) / 2])) {
        w->h[i] = w->h[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    w->h[i] = b;
}

static bigram heap_pop(bpe_work *w) {
    const bigram top = w->h[0], last = w->h[--w->nh];
    int i = 0;
    for (;;) {
        int c = 2 * i + 1;
        if (c >= w->nh) break;
        if (c + 1 < w->nh && bigram_less(&w->h[c + 1], &w->h[c])) c++;
        if (!bigram_less(&w->h[c], &last)) break;
        w->h[i] = w->h[c];
        i = c;
    }
    if (w->nh) w->h[i] = last;
    return top;
}

static void try_pair(const tokenizer *t, bpe_work *w, int left, int right) {
    if (left < 0 || right < 0) return;
    const int a = w->s[left].id, b = w->s[right].id;
    if (a < 0 || b < 0) return;
    int res;
    const int rank = merge_find(t, a, b, &res);
    if (rank >= 0) heap_push(w, (bigram){rank, left, right, a, b, res});
}

static int utf8_len(uint8_t c) {
    static const int lookup[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    return lookup[c >> 4];
}

typedef struct {
    int *out, n, cap;
} out_buf;

static void emit(out_buf *o, int id) {
    if (o->n < o->cap) o->out[o->n] = id;
    o->n++;
}

static void bpe_piece(const tokenizer *t, bpe_work *w, const char *p, int n, out_buf *o) {
    // a run of newlines that is a token as a whole stays whole
    if (p[0] == '\n') {
        const int id = tok_find(t, p, (size_t)n);
        if (id >= 0) {
            emit(o, id);
            return;
        }
    }
    w->ns = w->nh = 0;
    for (int off = 0; off < n;) {
        int cl = utf8_len((uint8_t)p[off]);
        if (cl > n - off) cl = n - off;
        if (w->ns == w->cap_s) {
            w->cap_s = w->cap_s ? 2 * w->cap_s : 256;
            w->s = (sym *)realloc(w->s, sizeof(sym) * w->cap_s);
        }
        w->s[w->ns] = (sym){tok_find(t, p + off, (size_t)cl), w->ns - 1, off + cl < n ? w->ns + 1 : -1, off, cl};
        w->ns++;
        off += cl;
    }
    for (int i = 1; i < w->ns; i++) try_pair(t, w, i - 1, i);
    while (w->nh) {
        const bigram b = heap_pop(w);
        sym *l = &w->s[b.left], *r = &w->s[b.right];
        if (!l->n || !r->n || l->id != b.lid || r->id != b.rid || l->next != b.right) continue;  // stale
        l->id = b.res;
        l->n += r->n;
        r->n = 0;
        l->next = r->next;
        if (r->next >= 0) w->s[r->next].prev = b.left;
        try_pair(t, w, l->prev, b.left);
        try_pair(t, w, b.left, l->next);
    }
    for (int i = 0; i >= 0 && i < w->ns; i = w->s[i].next) {
        const sym *s = &w->s[i];
        if (s->id >= 0) {
            emit(o, s->id);
        } else {  // outside the vocabulary: its bytes
            for (int k = 0; k < s->n; k++) {
                const int bt = t->byte_tok[(uint8_t)p[s->off + k]];
                if (bt >= 0) emit(o, bt);
            }
        }
    }
}

// raw text (no special tokens in it): spaces to U+2581, then pieces cut at newline runs
static void encode_raw(const tokenizer *t, bpe_work *w, const char *text, size_t n, out_buf *o) {
    size_t m = 0;
    for (size_t i = 0; i < n; i++) m += text[i] == ' ' ? 3 : 1;
    char *e = (char *)malloc(m ? m : 1);
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        if (text[i] == ' ') e[k++] = (char)0xE2, e[k++] = (char)0x96, e[k++] = (char)0x81;
        else e[k++] = text[i];
    }
    for (size_t i = 0; i < m;) {
        const int nl = e[i] == '\n';
        size_t j = i;
        while (j < m && (e[j] == '\n') == nl) j++;
        bpe_piece(t, w, e + i, (int)(j - i), o);
        i = j;
    }
    free(e);
}

int tok_encode(const tokenizer *t, const char *text, size_t n, int parse_special, int *out, int cap) {
    out_buf o = {out, 0, cap};
    bpe_work w = {0};
    size_t start = 0;
    for (size_t i = 0; i < n;) {
        int hit = -1;
        if (text[i] == '<')  // every control token of this vocabulary starts with '<'
            for (int s = 0; s < t->n_special; s++) {
                const int id = t->special[s];
                if (!parse_special && t->type[id] == 3) continue;  // user-defined tokens are always split out
                if (t->len[id] <= n - i && !memcmp(text + i, t->text[id], t->len[id])) {
                    hit = id;
                    break;
                }
            }
        if (hit < 0) {
            i++;
            continue;
        }
        if (i > start) encode_raw(t, &w, text + start, i - start, &o);
        emit(&o, hit);
        i += t->len[hit];
        start = i;
    }
    if (n > start) encode_raw(t, &w, text + start, n - start, &o);
    free(w.s);
    free(w.h);
    return o.n <= cap ? o.n : -1;
}

int tok_piece(const tokenizer *t, int id, char *buf, int cap) {
    if (id < 0 || id >= t->n_vocab) return 0;
    const char *s = t->text[id];
    const uint32_t n = t->len[id];
    if (t->type[id] == 6 && n == 6) {
        if (cap < 1) return 0;
        buf[0] = (char)strtol(s + 3, NULL, 16);
        return 1;
    }
    int k = 0;
    for (uint32_t i = 0; i < n && k < cap; i++) {
        if (i + 2 < n && (uint8_t)s[i] == 0xE2 && (uint8_t)s[i + 1] == 0x96 && (uint8_t)s[i + 2] == 0x81) {
            buf[k++] = ' ';
            i += 2;
        } else {
            buf[k++] = s[i];
        }
    }
    return k;
}
