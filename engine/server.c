// HTTP server: see server.h. Single-threaded on the HTTP side (the model's thread pool does the compute); each
// connection carries one request and is closed after the response.
#include "server.h"

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "json.h"

#pragma comment(lib, "ws2_32.lib")

// Gemma 4 special tokens the server acts on
enum {
    T_EOS = 1,
    T_TOOL_CALL = 48,
    T_TOOL_CALL_END = 49,
    T_TOOL_RESPONSE = 50,
    T_QUOTE = 52,  // <|"|>, the string delimiter of tool declarations and calls
    T_CHANNEL = 100,
    T_CHANNEL_END = 101,
    T_TURN_END = 106,
};

#define Q "<|\"|>"  // the template's string delimiter

static double now_ms(void) {
    static LARGE_INTEGER f;
    LARGE_INTEGER t;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return 1e3 * (double)t.QuadPart / (double)f.QuadPart;
}

// ---------------------------------------------------------------------------------------------------------------
// chat template (the logic of the GGUF's Jinja template, for the message shapes OpenAI clients send)

static int truthy(const jval *v) {
    if (!v) return 0;
    switch (v->t) {
    case J_NULL: return 0;
    case J_BOOL: return v->b;
    case J_NUM: return v->num != 0;
    case J_STR: return v->len > 0;
    default: return v->n > 0;
    }
}

static void put_trim(sbuf *b, const char *s, size_t n) {
    while (n && (*s == ' ' || *s == '\n' || *s == '\t' || *s == '\r')) s++, n--;
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\n' || s[n - 1] == '\t' || s[n - 1] == '\r')) n--;
    sb_put(b, s, n);
}

static void put_upper(sbuf *b, const char *s) {
    for (; *s; s++) {
        const char c = *s >= 'a' && *s <= 'z' ? (char)(*s - 32) : *s;
        sb_put(b, &c, 1);
    }
}

// member indices of an object in Jinja's dictsort order (keys compared case-insensitively)
static int *sorted_keys(const jval *o) {
    int *idx = (int *)malloc(sizeof(int) * (o->n ? o->n : 1));
    for (int i = 0; i < o->n; i++) idx[i] = i;
    for (int i = 1; i < o->n; i++)
        for (int j = i; j > 0 && _stricmp(o->keys[idx[j]], o->keys[idx[j - 1]]) < 0; j--) {
            const int x = idx[j];
            idx[j] = idx[j - 1], idx[j - 1] = x;
        }
    return idx;
}

static void fmt_arg(sbuf *b, const jval *v, int escape_keys) {
    switch (v->t) {
    case J_NULL: sb_puts(b, "null"); break;
    case J_BOOL: sb_puts(b, v->b ? "true" : "false"); break;
    case J_NUM: sb_json(b, v); break;
    case J_STR:
        sb_puts(b, Q);
        sb_put(b, v->str, v->len);
        sb_puts(b, Q);
        break;
    case J_ARR:
        sb_puts(b, "[");
        for (int i = 0; i < v->n; i++) {
            if (i) sb_puts(b, ",");
            fmt_arg(b, &v->items[i], escape_keys);
        }
        sb_puts(b, "]");
        break;
    case J_OBJ: {
        int *idx = sorted_keys(v);
        sb_puts(b, "{");
        for (int i = 0; i < v->n; i++) {
            if (i) sb_puts(b, ",");
            if (escape_keys) sb_puts(b, Q);
            sb_puts(b, v->keys[idx[i]]);
            if (escape_keys) sb_puts(b, Q);
            sb_puts(b, ":");
            fmt_arg(b, &v->items[idx[i]], escape_keys);
        }
        sb_puts(b, "}");
        free(idx);
        break;
    }
    }
}

static void comma_or_set(sbuf *b, int *add_comma) {
    if (*add_comma) sb_puts(b, ",");
    else *add_comma = 1;
}

static void fmt_required(sbuf *b, const jval *req) {
    sb_puts(b, "required:[");
    for (int i = 0; req && req->t == J_ARR && i < req->n; i++) {
        if (i) sb_puts(b, ",");
        sb_puts(b, Q);
        sb_puts(b, json_str(&req->items[i], ""));
        sb_puts(b, Q);
    }
    sb_puts(b, "]");
}

static void fmt_parameters(sbuf *b, const jval *props, int filter_keys) {
    static const char *standard[] = {"description", "type", "properties", "required", "nullable"};
    if (!props || props->t != J_OBJ) return;
    int *idx = sorted_keys(props), found_first = 0;
    for (int ii = 0; ii < props->n; ii++) {
        const char *key = props->keys[idx[ii]];
        const jval *value = &props->items[idx[ii]];
        if (filter_keys) {
            int std = 0;
            for (int s = 0; s < 5; s++) std |= !strcmp(key, standard[s]);
            if (std) continue;
        }
        if (found_first) sb_puts(b, ",");
        found_first = 1;
        sb_puts(b, key);
        sb_puts(b, ":{");
        int add_comma = 0;
        const char *desc = json_str(json_get(value, "description"), "");
        if (*desc) {
            sb_puts(b, "description:" Q);
            sb_puts(b, desc);
            sb_puts(b, Q);
            add_comma = 1;
        }
        char type[32] = "";
        snprintf(type, sizeof type, "%s", json_str(json_get(value, "type"), ""));
        for (char *c = type; *c; c++) *c = *c >= 'a' && *c <= 'z' ? (char)(*c - 32) : *c;
        if (!strcmp(type, "STRING")) {
            const jval *en = json_get(value, "enum");
            if (truthy(en)) {
                comma_or_set(b, &add_comma);
                sb_puts(b, "enum:");
                fmt_arg(b, en, 1);
            }
        } else if (!strcmp(type, "ARRAY")) {
            const jval *items = json_get(value, "items");
            if (items && items->t == J_OBJ && items->n) {
                comma_or_set(b, &add_comma);
                sb_puts(b, "items:{");
                int *ik = sorted_keys(items), nsi = 0;
                for (int k = 0; k < items->n; k++) {
                    const char *key2 = items->keys[ik[k]];
                    const jval *iv = &items->items[ik[k]];
                    if (iv->t == J_NULL) continue;
                    if (nsi) sb_puts(b, ",");
                    nsi = 1;
                    if (!strcmp(key2, "properties")) {
                        sb_puts(b, "properties:{");
                        fmt_parameters(b, iv, 0);
                        sb_puts(b, "}");
                    } else if (!strcmp(key2, "required")) {
                        fmt_required(b, iv);
                    } else if (!strcmp(key2, "type") && iv->t == J_STR) {
                        sb_puts(b, "type:" Q);
                        put_upper(b, iv->str);
                        sb_puts(b, Q);
                    } else {
                        sb_puts(b, key2);
                        sb_puts(b, ":");
                        fmt_arg(b, iv, 1);
                    }
                }
                free(ik);
                sb_puts(b, "}");
            }
        }
        if (truthy(json_get(value, "nullable"))) {
            comma_or_set(b, &add_comma);
            sb_puts(b, "nullable:true");
        }
        if (!strcmp(type, "OBJECT")) {
            const jval *p = json_get(value, "properties");
            comma_or_set(b, &add_comma);
            sb_puts(b, "properties:{");
            if (p && p->t == J_OBJ) fmt_parameters(b, p, 0);
            else fmt_parameters(b, value, 1);
            sb_puts(b, "}");
            const jval *req = json_get(value, "required");
            if (truthy(req)) {
                comma_or_set(b, &add_comma);
                fmt_required(b, req);
            }
        }
        comma_or_set(b, &add_comma);
        sb_puts(b, "type:" Q);
        sb_puts(b, type);
        sb_puts(b, Q "}");
    }
    free(idx);
}

static void fmt_tool(sbuf *b, const jval *tool) {
    const jval *fn = json_get(tool, "function");
    if (!fn) return;
    sb_puts(b, "<|tool>declaration:");
    sb_puts(b, json_str(json_get(fn, "name"), ""));
    sb_puts(b, "{description:" Q);
    sb_puts(b, json_str(json_get(fn, "description"), ""));
    sb_puts(b, Q);
    const jval *params = json_get(fn, "parameters");
    if (truthy(params)) {
        sb_puts(b, ",parameters:{");
        const jval *props = json_get(params, "properties");
        if (truthy(props)) {
            sb_puts(b, "properties:{");
            fmt_parameters(b, props, 0);
            sb_puts(b, "},");
        }
        const jval *req = json_get(params, "required");
        if (truthy(req)) {
            fmt_required(b, req);
            sb_puts(b, ",");
        }
        const char *ty = json_str(json_get(params, "type"), "");
        if (*ty) {
            sb_puts(b, "type:" Q);
            put_upper(b, ty);
            sb_puts(b, Q "}");
        }
    }
    sb_puts(b, "}<tool|>");
}

// message content as text: a string, or the text parts of a parts array (each trimmed; sep after each part)
static void content_text(sbuf *b, const jval *c, int trim, const char *sep) {
    if (!c) return;
    if (c->t == J_STR) {
        if (trim) put_trim(b, c->str, c->len);
        else sb_put(b, c->str, c->len);
    } else if (c->t == J_ARR) {
        for (int i = 0; i < c->n; i++) {
            const jval *it = &c->items[i];
            const char *ty = json_str(json_get(it, "type"), "text");
            if (!strcmp(ty, "text")) {
                const jval *t = json_get(it, "text");
                if (t && t->t == J_STR) {
                    if (trim) put_trim(b, t->str, t->len);
                    else sb_put(b, t->str, t->len);
                }
                sb_puts(b, sep);
            }
        }
    }
}

// the model's earlier answers lose their thinking (strip_thinking)
static void strip_thinking(sbuf *out, const char *s, size_t n) {
    sbuf r = {0};
    const char *end = s + n;
    while (s <= end) {
        const char *cut = strstr(s, "<channel|>");
        const char *pe = cut && cut < end ? cut : end;
        const char *open = NULL;
        for (const char *q = s; q + 10 <= pe; q++)
            if (!memcmp(q, "<|channel>", 10)) {
                open = q;
                break;
            }
        sb_put(&r, s, (size_t)((open ? open : pe) - s));
        if (pe == end) break;
        s = pe + 10;
    }
    put_trim(out, r.p ? r.p : "", r.n);
    sb_free(&r);
}

static void fmt_tool_call(sbuf *b, const jval *tc) {
    const jval *fn = json_get(tc, "function");
    sb_puts(b, "<|tool_call>call:");
    sb_puts(b, json_str(json_get(fn, "name"), ""));
    sb_puts(b, "{");
    const jval *args = json_get(fn, "arguments");
    jval *parsed = NULL;
    if (args && args->t == J_STR) {  // OpenAI sends the arguments as a JSON string: use them as a mapping
        parsed = json_parse(args->str, args->len);
        if (parsed && parsed->t == J_OBJ) args = parsed;
    }
    if (args && args->t == J_OBJ) {
        int *idx = sorted_keys(args);
        for (int i = 0; i < args->n; i++) {
            if (i) sb_puts(b, ",");
            sb_puts(b, args->keys[idx[i]]);
            sb_puts(b, ":");
            fmt_arg(b, &args->items[idx[i]], 0);
        }
        free(idx);
    } else if (args && args->t == J_STR) {
        size_t n = args->len;
        const char *s = args->str;
        while (n && (*s == ' ' || *s == '\n')) s++, n--;
        while (n && (s[n - 1] == ' ' || s[n - 1] == '\n')) n--;
        if (n >= 2 && s[0] == '{' && s[n - 1] == '}') s++, n -= 2;
        sb_put(b, s, n);
    }
    json_free(parsed);
    sb_puts(b, "}<tool_call|>");
}

static void fmt_tool_response(sbuf *b, const char *name, const jval *body) {
    sb_puts(b, "<|tool_response>response:");
    sb_puts(b, name);
    if (body && body->t == J_OBJ) {
        sb_puts(b, "{");
        int *idx = sorted_keys(body);
        for (int i = 0; i < body->n; i++) {
            if (i) sb_puts(b, ",");
            sb_puts(b, body->keys[idx[i]]);
            sb_puts(b, ":");
            fmt_arg(b, &body->items[idx[i]], 0);
        }
        free(idx);
        sb_puts(b, "}");
    } else {
        sb_puts(b, "{value:");
        if (body && body->t == J_ARR) {  // content parts: their text
            sbuf t = {0};
            content_text(&t, body, 0, "");
            sb_puts(b, Q);
            sb_put(b, t.p ? t.p : "", t.n);
            sb_puts(b, Q);
            sb_free(&t);
        } else if (body) {
            fmt_arg(b, body, 0);
        } else {
            sb_puts(b, Q Q);
        }
        sb_puts(b, "}");
    }
    sb_puts(b, "<tool_response|>");
}

// the text of a message's content (a model's without its thinking); returns whether it wrote more than whitespace
static int put_content(sbuf *b, const jval *content, int is_model) {
    const size_t before = b->n;
    if (is_model) {
        sbuf t = {0};
        content_text(&t, content, 0, "");
        strip_thinking(b, t.p ? t.p : "", t.n);
        sb_free(&t);
    } else {
        content_text(b, content, 1, "");
    }
    int has = 0;
    for (size_t k = before; k < b->n; k++) has |= !strchr(" \n\t\r", b->p[k]);
    return has;
}

// the prompt text for messages (+ tools), ending with the generation prompt
// keep_reasoning (not in the GGUF's template, which drops the reasoning of the turns before the last user message):
// every model turn keeps the reasoning the client sends back, so that with thinking on the prompt still extends the
// cached conversation and only the new message is prefilled. The context fills faster.
static int format_chat(sbuf *b, const jval *messages, const jval *tools, int thinking, int keep_reasoning) {
    if (!messages || messages->t != J_ARR) return -1;
    const jval *msg = messages->items;
    int n = messages->n, first = 0;
    sb_puts(b, "<bos>");
    const char *r0 = n ? json_str(json_get(&msg[0], "role"), "") : "";
    const int sys = n && (!strcmp(r0, "system") || !strcmp(r0, "developer"));
    const int has_tools = tools && tools->t == J_ARR && tools->n;
    const char *prev_type = NULL;  // think, tool, tool_call, tool_response
    if (thinking || has_tools || sys) {
        sb_puts(b, "<|turn>system\n");
        if (thinking) sb_puts(b, "<|think|>\n"), prev_type = "think";
        if (sys) {
            content_text(b, json_get(&msg[0], "content"), 1, " ");
            first = 1;
        }
        if (has_tools) {
            for (int i = 0; i < tools->n; i++) fmt_tool(b, &tools->items[i]);
            prev_type = "tool";
        }
        sb_puts(b, "<turn|>\n");
    }
    int last_user = -1;
    for (int i = first; i < n; i++)
        if (!strcmp(json_str(json_get(&msg[i], "role"), ""), "user")) last_user = i;
    const char *prev_non_tool_role = NULL;
    for (int i = first; i < n; i++) {
        const char *role0 = json_str(json_get(&msg[i], "role"), "user");
        if (!strcmp(role0, "tool")) continue;
        prev_type = NULL;
        const int is_model = !strcmp(role0, "assistant");
        const char *role = is_model ? "model" : role0;
        const int cont = is_model && prev_non_tool_role && !strcmp(prev_non_tool_role, "assistant");
        if (!cont) {
            sb_puts(b, "<|turn>");
            sb_puts(b, role);
            sb_puts(b, "\n");
        }
        const jval *calls = json_get(&msg[i], "tool_calls");
        const jval *think = json_get(&msg[i], "reasoning_content");
        if (!truthy(think)) think = json_get(&msg[i], "reasoning");
        if (truthy(think) && think->t == J_STR && (i > last_user || keep_reasoning)) {
            sb_puts(b, "<|channel>thought\n");
            sb_put(b, think->str, think->len);
            // the template adds a newline before <channel|>, which the model does not write: with keep_reasoning the
            // reasoning is written as generated, so that the tokens match the cache
            sb_puts(b, keep_reasoning ? "<channel|>" : "\n<channel|>");
        } else if (is_model && !cont && !thinking) {
            // Not in the GGUF's template: an earlier answer is written after the empty thought channel that ended its
            // generation prompt, i.e. as the model saw it. The prompt then extends the cached conversation token for
            // token and only the new turn is prefilled; without it the shared prefix stopped before the previous
            // answer, and past ~500 tokens back the sliding-window cache no longer held it, so the whole conversation
            // was prefilled again.
            sb_puts(b, "<|channel>thought\n<channel|>");
        }
        const int has_calls = calls && calls->t == J_ARR && calls->n;
        const jval *content = json_get(&msg[i], "content");
        // Not in the GGUF's template, which writes the content after the tool responses: a model message with calls
        // carries the text the model wrote before them (OpenAI messages put the answer after the results in a message
        // of its own), so it goes first, as generated. After the responses it read as a comment on the results (the
        // model then looped on it) and the prompt no longer extended the cached conversation.
        if (has_calls && is_model) put_content(b, content, 1);
        if (has_calls) {
            for (int k = 0; k < calls->n; k++) fmt_tool_call(b, &calls->items[k]);
            prev_type = "tool_call";
        }
        int responses = 0;
        if (has_calls)  // the role:tool messages that follow answer the calls
            for (int k = i + 1; k < n && !strcmp(json_str(json_get(&msg[k], "role"), ""), "tool"); k++) {
                const char *name = json_str(json_get(&msg[k], "name"), "unknown");
                const char *id = json_str(json_get(&msg[k], "tool_call_id"), NULL);
                for (int c = 0; id && c < calls->n; c++)
                    if (!strcmp(json_str(json_get(&calls->items[c], "id"), ""), id))
                        name = json_str(json_get(json_get(&calls->items[c], "function"), "name"), name);
                fmt_tool_response(b, name, json_get(&msg[k], "content"));
                responses = 1;
                prev_type = "tool_response";
            }
        const int has_content = has_calls && is_model ? 0 : put_content(b, content, is_model);
        const char *next_role = NULL;
        for (int k = i + 1; k < n && !next_role; k++) {
            const char *r = json_str(json_get(&msg[k], "role"), "");
            if (strcmp(r, "tool")) next_role = r;
        }
        const int continues = is_model && next_role && !strcmp(next_role, "assistant") && (!has_calls || responses);
        if (prev_type && !strcmp(prev_type, "tool_call") && !responses) sb_puts(b, "<|tool_response>");
        else if (continues) {
        } else if (!(responses && !has_content && !next_role)) sb_puts(b, "<turn|>\n");
        prev_non_tool_role = role0;
    }
    if (!prev_type || (strcmp(prev_type, "tool_response") && strcmp(prev_type, "tool_call"))) {
        sb_puts(b, "<|turn>model\n");
        if (!thinking) sb_puts(b, "<|channel>thought\n<channel|>");
    } else if (!strcmp(prev_type, "tool_response") && thinking) {
        sb_puts(b, "<|channel>thought\n");
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// tool calls in the model's output: call:NAME{key:value,...} with <|"|>-delimited strings, to OpenAI's JSON

static void skip_sp(const char **s, const char *e) {
    while (*s < e && (**s == ' ' || **s == '\n' || **s == '\t' || **s == '\r')) (*s)++;
}

static int dsl_value(const char **s, const char *e, sbuf *o, int depth) {
    skip_sp(s, e);
    if (*s >= e || depth > 32) return -1;
    const size_t ql = strlen(Q);
    if ((size_t)(e - *s) >= ql && !memcmp(*s, Q, ql)) {
        const char *a = *s + ql, *z = a;
        while (z < e && ((size_t)(e - z) < ql || memcmp(z, Q, ql))) z++;
        if (z >= e) return -1;
        sb_json_str(o, a, (size_t)(z - a));
        *s = z + ql;
        return 0;
    }
    if (**s == '{' || **s == '[') {
        const char close = **s == '{' ? '}' : ']';
        const int obj = close == '}';
        sb_put(o, *s, 1);
        (*s)++;
        for (int first = 1;; first = 0) {
            skip_sp(s, e);
            if (*s < e && **s == close) {
                (*s)++;
                break;
            }
            if (!first) {
                if (*s >= e || **s != ',') return -1;
                (*s)++;
                sb_puts(o, ",");
                skip_sp(s, e);
            }
            if (obj) {  // key: bare, or delimited
                if ((size_t)(e - *s) >= ql && !memcmp(*s, Q, ql)) {
                    if (dsl_value(s, e, o, depth + 1)) return -1;
                } else {
                    const char *a = *s;
                    while (*s < e && **s != ':') (*s)++;
                    const char *z = *s;
                    while (z > a && (z[-1] == ' ' || z[-1] == '"')) z--;
                    while (a < z && *a == '"') a++;
                    sb_json_str(o, a, (size_t)(z - a));
                }
                skip_sp(s, e);
                if (*s >= e || **s != ':') return -1;
                (*s)++;
                sb_puts(o, ":");
            }
            if (dsl_value(s, e, o, depth + 1)) return -1;
        }
        sb_put(o, &close, 1);
        return 0;
    }
    const char *a = *s;  // a literal: number, true, false, null, or bare text
    while (*s < e && **s != ',' && **s != '}' && **s != ']') (*s)++;
    const char *z = *s;
    while (z > a && (z[-1] == ' ' || z[-1] == '\n')) z--;
    const size_t n = (size_t)(z - a);
    char buf[64];
    if (n && n < sizeof buf) {
        memcpy(buf, a, n);
        buf[n] = 0;
        char *endp;
        strtod(buf, &endp);
        if (!*endp || !strcmp(buf, "true") || !strcmp(buf, "false") || !strcmp(buf, "null")) {
            sb_put(o, a, n);
            return 0;
        }
    }
    sb_json_str(o, a, n);
    return 0;
}

// "call:NAME{...}" -> name and arguments (a JSON object text); -1 if it does not parse
static int parse_tool_call(const char *s, size_t n, sbuf *name, sbuf *args) {
    const char *e = s + n;
    skip_sp(&s, e);
    if ((size_t)(e - s) < 5 || memcmp(s, "call:", 5)) return -1;
    s += 5;
    const char *a = s;
    while (s < e && *s != '{') s++;
    if (s >= e) return -1;
    put_trim(name, a, (size_t)(s - a));
    return dsl_value(&s, e, args, 0);
}

// ---------------------------------------------------------------------------------------------------------------
// sampling

typedef struct {
    float temperature, top_p, min_p;
    int top_k;
    uint64_t rng;
} sampler;

static uint64_t rng_next(uint64_t *s) {
    *s ^= *s >> 12, *s ^= *s << 25, *s ^= *s >> 27;
    return *s * 2685821657736338717ull;
}

static double rng_unit(uint64_t *s) { return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0); }

static int argmax_f(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best]) best = i;
    return best;
}

typedef struct {
    int id;
    float p;
} cand;

static int cand_desc(const void *a, const void *b) {
    const float x = ((const cand *)a)->p, y = ((const cand *)b)->p;
    return x < y ? 1 : x > y ? -1 : ((const cand *)a)->id - ((const cand *)b)->id;
}

// the sampling distribution of one row of logits after temperature, top-k, top-p and min-p: candidates with
// probabilities summing to 1, most likely first; returns the count
static int distribution(const sampler *sm, const float *logits, int n_vocab, cand *c) {
    const int best = argmax_f(logits, n_vocab);
    const float mx = logits[best], inv_t = 1.0f / sm->temperature;
    // tokens more than 30 nats below the best (after temperature) carry no probability in practice
    int k = 0;
    for (int i = 0; i < n_vocab; i++)
        if ((logits[i] - mx) * inv_t > -30.0f) c[k].id = i, c[k].p = (logits[i] - mx) * inv_t, k++;
    qsort(c, (size_t)k, sizeof(cand), cand_desc);
    if (sm->top_k > 0 && k > sm->top_k) k = sm->top_k;
    double sum = 0;
    for (int i = 0; i < k; i++) sum += (c[i].p = expf(c[i].p));
    if (sm->min_p > 0) {
        int j = 1;
        while (j < k && c[j].p >= sm->min_p * c[0].p) j++;
        for (int i = j; i < k; i++) sum -= c[i].p;
        k = j;
    }
    if (sm->top_p < 1.0f) {
        double acc = 0;
        int j = 0;
        while (j < k && acc < sm->top_p * sum) acc += c[j++].p;
        k = j > 0 ? j : 1;
        sum = 0;
        for (int i = 0; i < k; i++) sum += c[i].p;
    }
    for (int i = 0; i < k; i++) c[i].p = (float)(c[i].p / sum);
    return k;
}

// one token from the candidates, leaving out `skip` (renormalized); -1 when nothing is left
static int draw(sampler *sm, const cand *c, int k, int skip) {
    double total = 0;
    for (int i = 0; i < k; i++)
        if (c[i].id != skip) total += c[i].p;
    if (total <= 0) return -1;
    double u = rng_unit(&sm->rng) * total;
    int last = -1;
    for (int i = 0; i < k; i++) {
        if (c[i].id == skip) continue;
        last = c[i].id;
        if ((u -= c[i].p) <= 0) return c[i].id;
    }
    return last;
}

// ---------------------------------------------------------------------------------------------------------------
// generation, with the KV cache of the previous request reused when the new prompt starts the same way

typedef struct {
    model *m;
    mtp *d;
    const tokenizer *tk;
    const server_opts *o;
    int *kv_ids, n_kv;  // the tokens whose KV is in the cache, positions 0 .. n_kv - 1
    cand *cands;
    float *h_tgt, *h_dft;
} server;

// output side: token ids -> reasoning text, content text, tool calls
typedef struct {
    int state;  // 0 content, 1 channel name, 2 thought, 3 tool call
    sbuf content, reasoning, call, tool_calls_json;
    int n_calls;
    size_t content_sent, reasoning_sent;  // bytes already streamed
    char **stops;
    int n_stops;
    int stopped;  // a stop string was found in the content
} out_state;

static void out_token(out_state *s, const tokenizer *tk, int id) {
    char buf[256];
    if (id == T_CHANNEL) {
        s->state = 1;
        return;
    }
    if (id == T_CHANNEL_END) {
        s->state = 0;
        return;
    }
    if (id == T_TOOL_CALL) {
        s->state = 3;
        s->call.n = 0;
        return;
    }
    if (id == T_TOOL_CALL_END) {
        sbuf name = {0}, args = {0};
        if (parse_tool_call(s->call.p ? s->call.p : "", s->call.n, &name, &args) == 0) {
            sbuf *j = &s->tool_calls_json;
            sb_puts(j, s->n_calls ? "," : "");
            sb_printf(j, "{\"index\":%d,\"id\":\"call_%d_%u\",\"type\":\"function\",\"function\":{\"name\":", s->n_calls,
                      s->n_calls, (unsigned)GetTickCount());
            sb_json_str(j, name.p ? name.p : "", name.n);
            sb_puts(j, ",\"arguments\":");
            sb_json_str(j, args.p ? args.p : "{}", args.p ? args.n : 2);
            sb_puts(j, "}}");
            s->n_calls++;
        }
        sb_free(&name);
        sb_free(&args);
        s->state = 0;
        return;
    }
    const int n = tok_piece(tk, id, buf, sizeof buf);
    if (s->state == 1) {  // the channel's name ("thought") up to the newline
        const char *nl = memchr(buf, '\n', (size_t)n);
        if (nl) {
            s->state = 2;
            sb_put(&s->reasoning, nl + 1, (size_t)(buf + n - nl - 1));
        }
    } else if (s->state == 2) {
        sb_put(&s->reasoning, buf, (size_t)n);
    } else if (s->state == 3) {
        sb_put(&s->call, buf, (size_t)n);
    } else {
        sb_put(&s->content, buf, (size_t)n);
        for (int i = 0; i < s->n_stops; i++) {
            const size_t sl = strlen(s->stops[i]);
            const size_t from = s->content.n > sl + (size_t)n ? s->content.n - sl - (size_t)n : 0;
            const char *hit = sl ? strstr(s->content.p + from, s->stops[i]) : NULL;
            if (hit) {
                s->content.n = (size_t)(hit - s->content.p);
                s->content.p[s->content.n] = 0;
                s->stopped = 1;
            }
        }
    }
}

// how much of buffer b can be sent: whole UTF-8 characters, and (content) nothing a stop string could start
static size_t sendable(const sbuf *b, size_t sent, const out_state *s, int content, int final) {
    size_t n = b->n;
    if (final) return n;
    size_t k = n;  // back off an incomplete UTF-8 sequence at the end
    for (int i = 1; i <= 3 && i <= (int)n; i++) {
        const unsigned char c = (unsigned char)b->p[n - i];
        if ((c & 0xC0) == 0x80) continue;
        const int len = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        if (len > i) k = n - i;
        break;
    }
    if (content)
        for (int i = 0; i < s->n_stops; i++) {
            const size_t sl = strlen(s->stops[i]);
            for (size_t l = sl > 1 ? sl - 1 : 0; l > 0; l--)  // a suffix of the text that starts a stop string
                if (l <= k && !memcmp(b->p + k - l, s->stops[i], l)) {
                    k -= l;
                    break;
                }
        }
    return k > sent ? k : sent;
}

typedef struct {
    SOCKET sock;
    int stream, failed;
    const char *id, *model_name;
    long long created;
} client;

static int send_all(SOCKET s, const char *p, size_t n) {
    while (n) {
        const int k = send(s, p, (int)(n > 1 << 20 ? 1 << 20 : n), 0);
        if (k <= 0) return -1;
        p += k, n -= (size_t)k;
    }
    return 0;
}

static void stream_delta(client *c, const char *field, const char *s, size_t n, const char *raw_json) {
    if (!c->stream || c->failed) return;
    sbuf b = {0};
    sb_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":", c->id,
              c->created);
    sb_json_str(&b, c->model_name, strlen(c->model_name));
    sb_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{");
    if (raw_json) {
        sb_printf(&b, "\"%s\":%s", field, raw_json);
    } else {
        sb_printf(&b, "\"%s\":", field);
        sb_json_str(&b, s, n);
    }
    sb_puts(&b, "},\"finish_reason\":null}]}\n\n");
    if (send_all(c->sock, b.p, b.n)) c->failed = 1;
    sb_free(&b);
}

static void flush_out(client *c, out_state *s, int final) {
    size_t k = sendable(&s->reasoning, s->reasoning_sent, s, 0, final);
    if (k > s->reasoning_sent) {
        stream_delta(c, "reasoning_content", s->reasoning.p + s->reasoning_sent, k - s->reasoning_sent, NULL);
        s->reasoning_sent = k;
    }
    k = sendable(&s->content, s->content_sent, s, 1, final);
    if (k > s->content_sent) {
        stream_delta(c, "content", s->content.p + s->content_sent, k - s->content_sent, NULL);
        s->content_sent = k;
    }
}

static int is_stop_token(int id) { return id == T_TURN_END || id == T_EOS || id == T_TOOL_RESPONSE; }

typedef struct {
    int n_prompt, n_reused, n_gen, finish_length;
    double t_prompt, t_gen;
    int steps, drafted, accepted;
} gen_stats;

// --prefix-cache DIR: the first turn of a prompt (an agent's system prompt and tool declarations), when it has at least
// PREFIX_MIN tokens, is saved once as the KV state at its end and reloaded by any later request that starts with it, so
// that a new session prefills only its own messages. The in-memory cache cannot do this: another request in between
// (e.g. a title request) replaces it, and the sliding-window layers keep only their last window + 512 positions, so a
// state saved at the end of a conversation no longer holds them at the end of its first turn. One file per distinct
// first turn (a hash of its tokens), the PREFIX_KEEP most recently used kept.
#define PREFIX_MIN 2048
#define PREFIX_KEEP 4

static int prefix_end(const server *sv, const int *ids, int n) {
    if (!sv->o->prefix_dir) return 0;
    for (int i = 0; i < n - 1; i++)
        if (ids[i] == T_TURN_END) return i + 1 >= PREFIX_MIN ? i + 1 : 0;
    return 0;
}

static void prefix_path(char *path, size_t size, const char *dir, const int *ids, int n) {
    uint64_t h = 0xcbf29ce484222325ull;  // FNV-1a over the token ids
    for (int i = 0; i < n; i++)
        for (int b = 0; b < 4; b++) h = (h ^ (uint8_t)((uint32_t)ids[i] >> (8 * b))) * 0x100000001b3ull;
    snprintf(path, size, "%s\\%016llx-%d.state", dir, (unsigned long long)h, n);
}

static void prefix_save(server *sv, const char *path, const int *ids, int n) {
    char dir[MAX_PATH];  // create the folder and its parents
    snprintf(dir, sizeof dir, "%s", sv->o->prefix_dir);
    for (char *c = dir + 1; *c; c++)
        if ((*c == '\\' || *c == '/') && c[-1] != ':') {
            const char sep = *c;
            *c = 0;
            CreateDirectoryA(dir, NULL);
            *c = sep;
        }
    CreateDirectoryA(dir, NULL);
    const double t0 = now_ms();
    if (model_state_save(sv->m, path, ids, n) != 0) {
        fprintf(stderr, "prefix cache: cannot write %s\n", path);
        DeleteFileA(path);
        return;
    }
    fprintf(stderr, "prefix cache: saved %d tokens in %.0f ms\n", n, now_ms() - t0);
    // keep the PREFIX_KEEP most recently written or used files
    char pat[MAX_PATH], old[MAX_PATH];
    snprintf(pat, sizeof pat, "%s\\*.state", sv->o->prefix_dir);
    for (;;) {
        WIN32_FIND_DATAA fd;
        HANDLE fh = FindFirstFileA(pat, &fd);
        if (fh == INVALID_HANDLE_VALUE) return;
        int count = 0;
        FILETIME oldest = {0xFFFFFFFF, 0xFFFFFFFF};
        do {
            count++;
            if (CompareFileTime(&fd.ftLastWriteTime, &oldest) < 0) {
                oldest = fd.ftLastWriteTime;
                snprintf(old, sizeof old, "%s\\%s", sv->o->prefix_dir, fd.cFileName);
            }
        } while (FindNextFileA(fh, &fd));
        FindClose(fh);
        if (count <= PREFIX_KEEP || !DeleteFileA(old)) return;
    }
}

// marks a prefix file as used (its write time orders the files kept)
static void prefix_touch(const char *path) {
    HANDLE f = CreateFileA(path, FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
    if (f == INVALID_HANDLE_VALUE) return;
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    SetFileTime(f, NULL, NULL, &now);
    CloseHandle(f);
}

// Runs the prompt (reusing the cached prefix) and generates until a stop token, a stop string, max_tokens or the
// context limit. Each new token goes to out (and to the client when streaming).
static int generate(server *sv, const int *ids, int n, int max_tokens, sampler *sm, out_state *out, client *cl,
                    gen_stats *st) {
    model *m = sv->m;
    const int ctx = m->max_ctx, nv = (int)m->hp.n_vocab, greedy = sm->temperature <= 0;
    memset(st, 0, sizeof *st);
    st->n_prompt = n;
    // the reusable prefix: shared tokens, short of the prompt's last one, with the sliding-window rows still in the ring
    int k = 0;
    while (k < sv->n_kv && k < n - 1 && sv->kv_ids[k] == ids[k]) k++;
    for (uint32_t il = 0; il < m->hp.n_layer && k > 0; il++) {
        const layer *L = &m->L[il];
        // overwritten since (rejected drafts wrote up to PSL_MAX_LOGITS positions further): prefill again
        if (L->swa && L->kv_len < m->max_ctx && sv->n_kv + PSL_MAX_LOGITS - k > L->kv_len - L->window) k = 0;
    }
    double t0 = now_ms();
    // prefix cache: the state at the end of a long system turn, on disk (see server_opts.prefix_dir)
    char ppath[MAX_PATH] = {0};
    int sys_end = prefix_end(sv, ids, n);
    if (sys_end && k < sys_end) {
        prefix_path(ppath, sizeof ppath, sv->o->prefix_dir, ids, sys_end);
        const int k2 = model_state_load(m, ppath, ids, n);
        if (k2 < 0) k = 0;  // a broken file may have written part of the cache: prefill everything
        else if (k2 > k) {
            fprintf(stderr, "prefix cache: %d tokens loaded in %.0f ms\n", k2, now_ms() - t0);
            prefix_touch(ppath);
            k = k2;
            memcpy(sv->kv_ids, ids, sizeof(int) * (size_t)k);
        }
        if (k >= sys_end - 1) sys_end = 0;  // nothing to save
    } else {
        sys_end = 0;
    }
    st->n_reused = k;
    m->no_softcap = greedy;  // the softcap does not move the argmax, but it shapes the sampling distribution
    int pos = k;
    const float *logits = NULL;
    sv->n_kv = k;
    while (pos < n) {
        int c = n - pos < PSL_MAX_BATCH ? n - pos : PSL_MAX_BATCH;
        if (sys_end > pos && sys_end < pos + c) c = sys_end - pos;  // stop at the end of the system turn to save it
        logits = c == 1 ? model_forward(m, ids[pos], pos) : model_forward_batch(m, ids + pos, c, pos, 0);
        memcpy(sv->kv_ids + pos, ids + pos, sizeof(int) * c);
        pos += c;
        sv->n_kv = pos;
        if (pos == sys_end) prefix_save(sv, ppath, ids, sys_end);
    }
    memcpy(sv->h_tgt, model_hidden(m, 0), sizeof(float) * m->hp.n_embd);
    st->t_prompt = now_ms() - t0;
    t0 = now_ms();
    int tok = -1;
    if (greedy) tok = argmax_f(logits, nv);
    else {
        const int kc = distribution(sm, logits, nv, sv->cands);
        tok = draw(sm, sv->cands, kc, -1);
    }
    for (;;) {
        if (is_stop_token(tok)) break;
        out_token(out, sv->tk, tok);
        st->n_gen++;
        if (cl->stream) flush_out(cl, out, 0);
        if (out->stopped || cl->failed) break;
        if (st->n_gen >= max_tokens || pos >= ctx - 1) {
            st->finish_length = 1;
            break;
        }
        int K = sv->d ? sv->o->n_draft : 0;
        if (K > max_tokens - st->n_gen) K = max_tokens - st->n_gen;
        if (K > ctx - pos - 2) K = ctx - pos - 2;
        if (K > PSL_MAX_LOGITS - 1) K = PSL_MAX_LOGITS - 1;
        if (K <= 0) {
            logits = model_forward(m, tok, pos);
            sv->kv_ids[pos++] = tok;
            sv->n_kv = pos;
            memcpy(sv->h_tgt, model_hidden(m, 0), sizeof(float) * m->hp.n_embd);
            if (greedy) tok = argmax_f(logits, nv);
            else tok = draw(sm, sv->cands, distribution(sm, logits, nv, sv->cands), -1);
            continue;
        }
        // draft K tokens with the MTP head, verify tok + drafts in one batch
        int seq[PSL_MAX_LOGITS];
        seq[0] = tok;
        const float *hin = sv->h_tgt;
        for (int i = 0; i < K; i++) {
            const float *lg = mtp_step(sv->d, m, seq[i], pos, hin, sv->h_dft);
            seq[i + 1] = mtp_token(sv->d, argmax_f(lg, sv->d->n_out));
            hin = sv->h_dft;
        }
        const float *rows = model_forward_batch(m, seq, K + 1, pos, 1);
        int j = 0, next = -1;
        for (;; j++) {
            const float *row = rows + (size_t)j * nv;
            if (greedy) {
                next = argmax_f(row, nv);
                if (j < K && next == seq[j + 1] && !is_stop_token(next)) {
                    out_token(out, sv->tk, next);
                    st->n_gen++;
                    if (out->stopped || st->n_gen >= max_tokens) break;
                    continue;
                }
                break;
            }
            // speculative sampling with a deterministic draft: accept it with its probability, else draw from the
            // rest of the distribution
            const int kc = distribution(sm, row, nv, sv->cands);
            if (j < K) {
                float pd = 0;
                for (int i = 0; i < kc; i++)
                    if (sv->cands[i].id == seq[j + 1]) pd = sv->cands[i].p;
                if (rng_unit(&sm->rng) < pd && !is_stop_token(seq[j + 1])) {
                    out_token(out, sv->tk, seq[j + 1]);
                    st->n_gen++;
                    if (out->stopped || st->n_gen >= max_tokens) {
                        next = -1;
                        break;
                    }
                    continue;
                }
                next = draw(sm, sv->cands, kc, seq[j + 1]);
                if (next < 0) next = seq[j + 1];
            } else {
                next = draw(sm, sv->cands, kc, -1);
            }
            break;
        }
        st->steps++, st->drafted += K, st->accepted += j;
        for (int i = 0; i <= j; i++) sv->kv_ids[pos + i] = seq[i];
        pos += j + 1;
        sv->n_kv = pos;
        memcpy(sv->h_tgt, model_hidden(m, j), sizeof(float) * m->hp.n_embd);
        if (cl->stream) flush_out(cl, out, 0);
        if (out->stopped || cl->failed) break;
        if (st->n_gen >= max_tokens) {
            st->finish_length = 1;
            break;
        }
        tok = next;
    }
    st->t_gen = now_ms() - t0;
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// HTTP

static void send_response(SOCKET s, int code, const char *ctype, const char *body, size_t n) {
    sbuf h = {0};
    const char *msg = code == 200 ? "OK" : code == 204 ? "No Content" : code == 400 ? "Bad Request"
                      : code == 404 ? "Not Found" : "Internal Server Error";
    sb_printf(&h,
              "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n"
              "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\n"
              "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n",
              code, msg, ctype, n);
    send_all(s, h.p, h.n);
    if (n) send_all(s, body, n);
    sb_free(&h);
}

static void send_error(SOCKET s, int code, const char *message) {
    sbuf b = {0};
    sb_puts(&b, "{\"error\":{\"message\":");
    sb_json_str(&b, message, strlen(message));
    sb_printf(&b, ",\"type\":\"%s\",\"code\":%d}}", code == 400 ? "invalid_request_error" : "server_error", code);
    send_response(s, code, "application/json", b.p, b.n);
    sb_free(&b);
}

static void handle_chat(server *sv, SOCKET s, const jval *req) {
    const jval *messages = json_get(req, "messages");
    if (!messages || messages->t != J_ARR || !messages->n) {
        send_error(s, 400, "messages: a non-empty array is required");
        return;
    }
    const jval *kw = json_get(req, "chat_template_kwargs");
    // an explicit enable_thinking wins over reasoning_effort (OpenCode 2 sends reasoning_effort "low" with its own
    // model settings, e.g. enable_thinking false for titles); reasoning_effort alone switches thinking on unless
    // "none" or "minimal"
    const jval *et = json_get(kw, "enable_thinking");
    if (!et) et = json_get(req, "enable_thinking");
    const char *effort = json_str(json_get(req, "reasoning_effort"), NULL);
    int thinking = et ? json_bool(et, 0) : effort ? strcmp(effort, "none") != 0 && strcmp(effort, "minimal") != 0 : 0;
    sbuf prompt = {0};
    format_chat(&prompt, messages, json_get(req, "tools"), thinking, json_bool(json_get(kw, "keep_reasoning"), 0));
    // after a tool response with thinking on, the prompt itself opens the thought channel: the output starts there
    static const char open_thought[] = "<|channel>thought\n";
    const size_t ot = sizeof open_thought - 1;
    const int in_thought = prompt.n >= ot && !memcmp(prompt.p + prompt.n - ot, open_thought, ot);
    const int ctx = sv->m->max_ctx;
    int *ids = (int *)malloc(sizeof(int) * (prompt.n + 2));
    const int n = tok_encode(sv->tk, prompt.p, prompt.n, 1, ids, (int)prompt.n + 2);
    sb_free(&prompt);
    int max_tokens = (int)json_num(json_get(req, "max_completion_tokens"),
                                   json_num(json_get(req, "max_tokens"), sv->o->max_tokens));
    if (max_tokens <= 0) max_tokens = sv->o->max_tokens;
    if (n <= 0 || n >= ctx - 1) {
        // worded like llama.cpp's error: clients such as OpenCode match it and compact the conversation
        char msg[160];
        snprintf(msg, sizeof msg, "the request exceeds the available context size: the prompt has %d tokens, the context %d",
                 n, ctx);
        send_error(s, 400, msg);
        free(ids);
        return;
    }
    if (max_tokens > ctx - n) max_tokens = ctx - n;
    sampler sm = {(float)json_num(json_get(req, "temperature"), 1.0), (float)json_num(json_get(req, "top_p"), 0.95),
                  (float)json_num(json_get(req, "min_p"), 0.0), (int)json_num(json_get(req, "top_k"), 64), 0};
    const jval *seed = json_get(req, "seed");
    sm.rng = seed && seed->t == J_NUM ? (uint64_t)seed->num * 0x9E3779B97F4A7C15ull + 1 : (uint64_t)now_ms() * 2654435761u + 1;
    if (sm.top_p <= 0 || sm.top_p > 1) sm.top_p = 1;
    out_state out = {0};
    out.state = in_thought ? 2 : 0;
    const jval *stop = json_get(req, "stop");
    char *stops[8];
    if (stop && stop->t == J_STR && stop->len) stops[out.n_stops++] = stop->str;
    for (int i = 0; stop && stop->t == J_ARR && i < stop->n && out.n_stops < 8; i++)
        if (stop->items[i].t == J_STR && stop->items[i].len) stops[out.n_stops++] = stop->items[i].str;
    out.stops = stops;
    char id[48];
    static unsigned req_no;
    snprintf(id, sizeof id, "chatcmpl-%u-%u", (unsigned)time(NULL), ++req_no);
    client cl = {s, json_bool(json_get(req, "stream"), 0), 0, id, sv->o->name, (long long)time(NULL)};
    const int usage_in_stream = json_bool(json_get(json_get(req, "stream_options"), "include_usage"), 0);
    if (cl.stream) {
        const char *h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                        "Connection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        if (send_all(s, h, strlen(h))) cl.failed = 1;
        stream_delta(&cl, "role", NULL, 0, "\"assistant\"");
    }
    gen_stats st;
    generate(sv, ids, n, max_tokens, &sm, &out, &cl, &st);
    free(ids);
    // debugging the prefix reuse of a client: PSL_DUMP_CONTEXT=DIR writes DIR/<request number>.txt, the cached
    // context after the request (prompt + generated tokens) as text, one token piece after another; the first line
    // gives the prompt and reused token counts
    const char *dump_dir = getenv("PSL_DUMP_CONTEXT");
    if (dump_dir) {
        char path[MAX_PATH];
        snprintf(path, sizeof path, "%s\\%04u.txt", dump_dir, req_no);
        FILE *f = fopen(path, "wb");
        if (f) {
            fprintf(f, "prompt %d reused %d context %d\n", st.n_prompt, st.n_reused, sv->n_kv);
            char piece[256];
            for (int i = 0; i < sv->n_kv; i++) {
                const int len = tok_piece(sv->tk, sv->kv_ids[i], piece, (int)sizeof piece);
                if (len > 0) fwrite(piece, 1, (size_t)len, f);
                if (i + 1 == st.n_prompt) fputs("\x01", f);  // marks the end of the prompt
            }
            fclose(f);
        }
    }
    const char *finish = out.n_calls ? "tool_calls" : st.finish_length ? "length" : "stop";
    sbuf usage = {0};
    sb_printf(&usage,
              "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
              "\"prompt_tokens_details\":{\"cached_tokens\":%d}},"
              "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.1f,\"predicted_n\":%d,\"predicted_ms\":%.1f,"
              "\"predicted_per_second\":%.2f,\"draft_n\":%d,\"draft_n_accepted\":%d}",
              st.n_prompt, st.n_gen, st.n_prompt + st.n_gen, st.n_reused, st.n_prompt - st.n_reused, st.t_prompt,
              st.n_gen, st.t_gen, st.t_gen > 0 ? 1e3 * st.n_gen / st.t_gen : 0.0, st.drafted, st.accepted);
    if (cl.stream) {
        flush_out(&cl, &out, 1);
        if (out.n_calls) {
            sbuf tc = {0};
            sb_printf(&tc, "[%s]", out.tool_calls_json.p);
            stream_delta(&cl, "tool_calls", NULL, 0, tc.p);
            sb_free(&tc);
        }
        sbuf b = {0};
        sb_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":", id,
                  cl.created);
        sb_json_str(&b, sv->o->name, strlen(sv->o->name));
        sb_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],%s}\n\n", finish, usage.p);
        if (usage_in_stream) {  // OpenAI's form: a last chunk with no choices
            sb_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"choices\":[],%s}\n\n",
                      id, cl.created, usage.p);
        }
        sb_puts(&b, "data: [DONE]\n\n");
        if (!cl.failed) send_all(s, b.p, b.n);
        sb_free(&b);
    } else {
        sbuf b = {0};
        sb_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":", id, cl.created);
        sb_json_str(&b, sv->o->name, strlen(sv->o->name));
        sb_puts(&b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if (out.content.n || !out.n_calls) sb_json_str(&b, out.content.p ? out.content.p : "", out.content.n);
        else sb_puts(&b, "null");
        if (out.reasoning.n) {
            sb_puts(&b, ",\"reasoning_content\":");
            sb_json_str(&b, out.reasoning.p, out.reasoning.n);
        }
        if (out.n_calls) sb_printf(&b, ",\"tool_calls\":[%s]", out.tool_calls_json.p);
        sb_printf(&b, "},\"finish_reason\":\"%s\"}],%s}", finish, usage.p);
        send_response(s, 200, "application/json", b.p, b.n);
        sb_free(&b);
    }
    fprintf(stderr, "%s: prompt %d tokens (%d reused) in %.0f ms, %d tokens in %.0f ms (%.1f t/s)", id, st.n_prompt,
            st.n_reused, st.t_prompt, st.n_gen, st.t_gen, st.t_gen > 0 ? 1e3 * st.n_gen / st.t_gen : 0.0);
    if (st.steps) fprintf(stderr, ", MTP %.2f tokens per step", (double)(st.n_gen) / st.steps);
    fprintf(stderr, "%s\n", cl.failed ? ", client gone" : "");
    sb_free(&usage);
    sb_free(&out.content);
    sb_free(&out.reasoning);
    sb_free(&out.call);
    sb_free(&out.tool_calls_json);
}

static void handle(server *sv, SOCKET s, const char *method, const char *path, const char *body, size_t blen) {
    if (!strcmp(method, "OPTIONS")) {
        send_response(s, 204, "text/plain", "", 0);
        return;
    }
    if (!strcmp(method, "GET") && (!strcmp(path, "/health") || !strcmp(path, "/v1/health"))) {
        const char *ok = "{\"status\":\"ok\"}";
        send_response(s, 200, "application/json", ok, strlen(ok));
        return;
    }
    if (!strcmp(method, "GET") && (!strcmp(path, "/v1/models") || !strcmp(path, "/models"))) {
        sbuf b = {0};
        sb_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
        sb_json_str(&b, sv->o->name, strlen(sv->o->name));
        sb_printf(&b, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"local\",\"meta\":{\"n_ctx\":%d}}]}",
                  (long long)time(NULL), sv->m->max_ctx);
        send_response(s, 200, "application/json", b.p, b.n);
        sb_free(&b);
        return;
    }
    if (!strcmp(method, "POST") &&
        (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/chat/completions") || !strcmp(path, "/tokenize"))) {
        jval *req = json_parse(body, blen);
        if (!req || req->t != J_OBJ) {
            send_error(s, 400, "the body is not a JSON object");
        } else if (!strcmp(path, "/tokenize")) {
            const jval *c = json_get(req, "content");
            const char *text = json_str(c, "");
            const size_t tl = c && c->t == J_STR ? c->len : 0;
            int *ids = (int *)malloc(sizeof(int) * (tl + 1));
            const int k = tok_encode(sv->tk, text, tl, 1, ids, (int)tl + 1);
            sbuf b = {0};
            sb_puts(&b, "{\"tokens\":[");
            for (int i = 0; i < k; i++) sb_printf(&b, i ? ",%d" : "%d", ids[i]);
            sb_puts(&b, "]}");
            send_response(s, 200, "application/json", b.p, b.n);
            sb_free(&b);
            free(ids);
        } else {
            handle_chat(sv, s, req);
        }
        json_free(req);
        return;
    }
    send_error(s, 404, "not found");
}

// reads one request: method, path, body (Content-Length)
static int read_request(SOCKET s, char **buf, size_t *blen, char *method, char *path, const char **body) {
    size_t cap = 65536, n = 0;
    char *b = (char *)malloc(cap + 1);
    size_t hend = 0, clen = 0;
    for (;;) {
        if (n == cap) {
            if (cap > ((size_t)256 << 20)) break;
            cap *= 2;
            b = (char *)realloc(b, cap + 1);
        }
        const int k = recv(s, b + n, (int)(cap - n), 0);
        if (k <= 0) break;
        n += (size_t)k;
        b[n] = 0;
        if (!hend) {
            char *e = strstr(b, "\r\n\r\n");
            if (!e) continue;
            hend = (size_t)(e - b) + 4;
            for (char *l = b; l < e; l = strstr(l, "\r\n") + 2)
                if (!_strnicmp(l, "Content-Length:", 15)) clen = (size_t)_atoi64(l + 15);
        }
        if (hend && n >= hend + clen) break;
    }
    if (!hend || sscanf(b, "%15s %1023s", method, path) != 2) {
        free(b);
        return -1;
    }
    char *q = strchr(path, '?');
    if (q) *q = 0;
    *buf = b;
    *body = b + hend;
    *blen = n - hend < clen ? n - hend : clen;
    return 0;
}

int server_run(model *m, mtp *d, const tokenizer *tk, const server_opts *o) {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa)) return 1;
    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    BOOL yes = TRUE;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof yes);
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((u_short)o->port);
    if (inet_pton(AF_INET, o->host ? o->host : "127.0.0.1", &addr.sin_addr) != 1 ||
        bind(ls, (struct sockaddr *)&addr, sizeof addr) || listen(ls, 16)) {
        fprintf(stderr, "cannot listen on %s:%d\n", o->host ? o->host : "127.0.0.1", o->port);
        return 1;
    }
    server sv = {m, d, tk, o, (int *)malloc(sizeof(int) * (m->max_ctx + PSL_MAX_LOGITS)), 0,
                 (cand *)malloc(sizeof(cand) * m->hp.n_vocab), (float *)malloc(sizeof(float) * m->hp.n_embd),
                 (float *)malloc(sizeof(float) * m->hp.n_embd)};
    fprintf(stderr, "listening on http://%s:%d (model %s, context %d%s)\n", o->host ? o->host : "127.0.0.1", o->port,
            o->name, m->max_ctx, d ? ", MTP" : "");
    for (;;) {
        SOCKET s = accept(ls, NULL, NULL);
        if (s == INVALID_SOCKET) continue;
        int one = 1;
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
        char method[16], path[1024], *buf = NULL;
        const char *body;
        size_t blen;
        if (read_request(s, &buf, &blen, method, path, &body) == 0) handle(&sv, s, method, path, body, blen);
        free(buf);
        shutdown(s, SD_SEND);
        closesocket(s);
    }
}
