#include "json.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *s, *e;
    int depth;
} jparser;

static void skip_ws(jparser *p) {
    while (p->s < p->e && (*p->s == ' ' || *p->s == '\t' || *p->s == '\n' || *p->s == '\r')) p->s++;
}

static int parse_value(jparser *p, jval *v);

static void put_utf8(char **o, uint32_t c) {
    char *q = *o;
    if (c < 0x80) *q++ = (char)c;
    else if (c < 0x800) *q++ = (char)(0xC0 | c >> 6), *q++ = (char)(0x80 | (c & 63));
    else if (c < 0x10000)
        *q++ = (char)(0xE0 | c >> 12), *q++ = (char)(0x80 | (c >> 6 & 63)), *q++ = (char)(0x80 | (c & 63));
    else
        *q++ = (char)(0xF0 | c >> 18), *q++ = (char)(0x80 | (c >> 12 & 63)), *q++ = (char)(0x80 | (c >> 6 & 63)),
        *q++ = (char)(0x80 | (c & 63));
    *o = q;
}

static int hex4(const char *s, uint32_t *c) {
    *c = 0;
    for (int i = 0; i < 4; i++) {
        const char h = s[i];
        *c <<= 4;
        if (h >= '0' && h <= '9') *c |= (uint32_t)(h - '0');
        else if (h >= 'a' && h <= 'f') *c |= (uint32_t)(h - 'a' + 10);
        else if (h >= 'A' && h <= 'F') *c |= (uint32_t)(h - 'A' + 10);
        else return -1;
    }
    return 0;
}

static int parse_string(jparser *p, char **out, size_t *len) {
    if (p->s >= p->e || *p->s != '"') return -1;
    const char *s = ++p->s;
    while (p->s < p->e && *p->s != '"') p->s += *p->s == '\\' ? 2 : 1;
    if (p->s >= p->e) return -1;
    const char *end = p->s++;
    char *o = (char *)malloc((size_t)(end - s) + 1), *q = o;  // escapes never grow the text
    if (!o) return -1;
    while (s < end) {
        if (*s != '\\') {
            *q++ = *s++;
            continue;
        }
        s++;
        switch (*s++) {
        case '"': *q++ = '"'; break;
        case '\\': *q++ = '\\'; break;
        case '/': *q++ = '/'; break;
        case 'b': *q++ = '\b'; break;
        case 'f': *q++ = '\f'; break;
        case 'n': *q++ = '\n'; break;
        case 'r': *q++ = '\r'; break;
        case 't': *q++ = '\t'; break;
        case 'u': {
            uint32_t c, c2;
            if (end - s < 4 || hex4(s, &c)) goto bad;
            s += 4;
            if (c >= 0xD800 && c < 0xDC00 && end - s >= 6 && s[0] == '\\' && s[1] == 'u' && !hex4(s + 2, &c2) &&
                c2 >= 0xDC00 && c2 < 0xE000) {
                c = 0x10000 + ((c - 0xD800) << 10) + (c2 - 0xDC00);
                s += 6;
            } else if (c >= 0xD800 && c < 0xE000) {
                c = 0xFFFD;  // a lone surrogate
            }
            put_utf8(&q, c);
            break;
        }
        default: goto bad;
        }
    }
    *q = 0;
    *out = o;
    *len = (size_t)(q - o);
    return 0;
bad:
    free(o);
    return -1;
}

static int push(jval *v, jval *item, char *key) {
    if ((v->n & (v->n - 1)) == 0) {  // capacity doubles at powers of two
        const int cap = v->n ? 2 * v->n : 1;
        jval *it = (jval *)realloc(v->items, sizeof(jval) * cap);
        if (!it) return -1;
        v->items = it;
        if (v->t == J_OBJ) {
            char **k = (char **)realloc(v->keys, sizeof(char *) * cap);
            if (!k) return -1;
            v->keys = k;
        }
    }
    v->items[v->n] = *item;
    if (v->t == J_OBJ) v->keys[v->n] = key;
    v->n++;
    return 0;
}

static void free_inner(jval *v) {
    free(v->str);
    for (int i = 0; i < v->n; i++) {
        free_inner(&v->items[i]);
        if (v->keys) free(v->keys[i]);
    }
    free(v->items);
    free(v->keys);
}

static int parse_value(jparser *p, jval *v) {
    memset(v, 0, sizeof *v);
    skip_ws(p);
    if (p->s >= p->e || ++p->depth > 64) return -1;
    int rc = 0;
    const char c = *p->s;
    if (c == '{' || c == '[') {
        v->t = c == '{' ? J_OBJ : J_ARR;
        p->s++;
        skip_ws(p);
        if (p->s < p->e && *p->s == (c == '{' ? '}' : ']')) {
            p->s++;
        } else {
            for (;;) {
                char *key = NULL;
                size_t kl;
                if (v->t == J_OBJ) {
                    skip_ws(p);
                    if (parse_string(p, &key, &kl)) return -1;
                    skip_ws(p);
                    if (p->s >= p->e || *p->s != ':') {
                        free(key);
                        return -1;
                    }
                    p->s++;
                }
                jval item;
                if (parse_value(p, &item) || push(v, &item, key)) {
                    free_inner(&item);
                    free(key);
                    return -1;
                }
                skip_ws(p);
                if (p->s < p->e && *p->s == ',') {
                    p->s++;
                    continue;
                }
                if (p->s < p->e && *p->s == (v->t == J_OBJ ? '}' : ']')) {
                    p->s++;
                    break;
                }
                return -1;
            }
        }
    } else if (c == '"') {
        v->t = J_STR;
        rc = parse_string(p, &v->str, &v->len);
    } else if (p->e - p->s >= 4 && !memcmp(p->s, "true", 4)) {
        v->t = J_BOOL, v->b = 1, p->s += 4;
    } else if (p->e - p->s >= 5 && !memcmp(p->s, "false", 5)) {
        v->t = J_BOOL, p->s += 5;
    } else if (p->e - p->s >= 4 && !memcmp(p->s, "null", 4)) {
        v->t = J_NULL, p->s += 4;
    } else if (c == '-' || (c >= '0' && c <= '9')) {
        char buf[64];
        size_t k = 0;
        while (p->s < p->e && k < sizeof buf - 1 && strchr("+-0123456789.eE", *p->s)) buf[k++] = *p->s++;
        buf[k] = 0;
        char *endp;
        v->t = J_NUM;
        v->num = strtod(buf, &endp);
        rc = *endp ? -1 : 0;
    } else {
        rc = -1;
    }
    p->depth--;
    return rc;
}

jval *json_parse(const char *s, size_t n) {
    jparser p = {s, s + n, 0};
    jval *v = (jval *)calloc(1, sizeof(jval));
    if (!v) return NULL;
    if (parse_value(&p, v)) {
        free_inner(v);
        free(v);
        return NULL;
    }
    skip_ws(&p);
    if (p.s != p.e) {
        json_free(v);
        return NULL;
    }
    return v;
}

void json_free(jval *v) {
    if (!v) return;
    free_inner(v);
    free(v);
}

const jval *json_get(const jval *o, const char *key) {
    if (!o || o->t != J_OBJ) return NULL;
    for (int i = o->n - 1; i >= 0; i--)
        if (!strcmp(o->keys[i], key)) return &o->items[i];
    return NULL;
}

const char *json_str(const jval *v, const char *dflt) { return v && v->t == J_STR ? v->str : dflt; }
double json_num(const jval *v, double dflt) { return v && v->t == J_NUM ? v->num : dflt; }
int json_bool(const jval *v, int dflt) { return v && v->t == J_BOOL ? v->b : dflt; }

void sb_put(sbuf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < b->n + n + 1) cap *= 2;
        char *p = (char *)realloc(b->p, cap);
        if (!p) abort();
        b->p = p, b->cap = cap;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}

void sb_puts(sbuf *b, const char *s) { sb_put(b, s, strlen(s)); }

void sb_printf(sbuf *b, const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    const int k = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (k < 0) return;
    if ((size_t)k < sizeof buf) {
        sb_put(b, buf, (size_t)k);
        return;
    }
    char *big = (char *)malloc((size_t)k + 1);
    if (!big) abort();
    va_start(ap, fmt);
    vsnprintf(big, (size_t)k + 1, fmt, ap);
    va_end(ap);
    sb_put(b, big, (size_t)k);
    free(big);
}

void sb_json_str(sbuf *b, const char *s, size_t n) {
    sb_put(b, "\"", 1);
    size_t run = 0;
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)s[i];
        const char *esc = NULL;
        char u[8];
        if (c == '"') esc = "\\\"";
        else if (c == '\\') esc = "\\\\";
        else if (c == '\n') esc = "\\n";
        else if (c == '\r') esc = "\\r";
        else if (c == '\t') esc = "\\t";
        else if (c < 0x20) snprintf(u, sizeof u, "\\u%04x", c), esc = u;
        if (!esc) continue;
        sb_put(b, s + run, i - run);
        sb_puts(b, esc);
        run = i + 1;
    }
    sb_put(b, s + run, n - run);
    sb_put(b, "\"", 1);
}

void sb_json(sbuf *b, const jval *v) {
    switch (v->t) {
    case J_NULL: sb_puts(b, "null"); break;
    case J_BOOL: sb_puts(b, v->b ? "true" : "false"); break;
    case J_NUM:
        if (v->num == (double)(long long)v->num && v->num > -1e15 && v->num < 1e15) sb_printf(b, "%lld", (long long)v->num);
        else sb_printf(b, "%.17g", v->num);
        break;
    case J_STR: sb_json_str(b, v->str, v->len); break;
    case J_ARR:
    case J_OBJ:
        sb_put(b, v->t == J_OBJ ? "{" : "[", 1);
        for (int i = 0; i < v->n; i++) {
            if (i) sb_put(b, ",", 1);
            if (v->t == J_OBJ) {
                sb_json_str(b, v->keys[i], strlen(v->keys[i]));
                sb_put(b, ":", 1);
            }
            sb_json(b, &v->items[i]);
        }
        sb_put(b, v->t == J_OBJ ? "}" : "]", 1);
        break;
    }
}

void sb_free(sbuf *b) {
    free(b->p);
    b->p = NULL, b->n = b->cap = 0;
}
