// Minimal JSON: a DOM parser and a string builder with JSON escaping, for the HTTP server.
#pragma once
#include <stddef.h>

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;

typedef struct jval {
    jtype t;
    int b;
    double num;
    char *str;  // J_STR: UTF-8, NUL-terminated (len bytes, may hold NULs)
    size_t len;
    struct jval *items;  // J_ARR, J_OBJ: n values
    char **keys;         // J_OBJ: n keys
    int n;
} jval;

// Parses s[0 .. n); NULL on a syntax error.
jval *json_parse(const char *s, size_t n);
void json_free(jval *v);
// Member of an object (the last one with that key), or NULL.
const jval *json_get(const jval *o, const char *key);
const char *json_str(const jval *v, const char *dflt);  // the string, or dflt when v is not a string
double json_num(const jval *v, double dflt);
int json_bool(const jval *v, int dflt);

typedef struct {
    char *p;
    size_t n, cap;
} sbuf;

void sb_put(sbuf *b, const char *s, size_t n);
void sb_puts(sbuf *b, const char *s);
void sb_printf(sbuf *b, const char *fmt, ...);
void sb_json_str(sbuf *b, const char *s, size_t n);  // a quoted, escaped JSON string
void sb_json(sbuf *b, const jval *v);                // a value, compact (object members in their order)
void sb_free(sbuf *b);
