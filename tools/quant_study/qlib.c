// qlib.dll: ik_llama.cpp's quantizers for Python (ctypes), used by gptq_quant.py. One call quantizes float32 rows
// with an importance vector and returns both the quantized bytes and their dequantization (what the model will see).
// Thread safe after ql_init(type) (the quantizers only read their tables). Build against a static CMake build of
// ik_llama.cpp's ggml, in a vcvarsarm64 environment:
//   clang --target=arm64-pc-windows-msvc -O2 -D_CRT_SECURE_NO_WARNINGS -c qlib.c -I <ik>/ggml/include
//   clang++ --target=arm64-pc-windows-msvc -shared qlib.o <ik>/build/ggml/src/ggml.lib -fuse-ld=lld -o qlib.dll
#include <stdint.h>
#include <stdlib.h>

#include "ggml.h"

#define EXPORT __declspec(dllexport)

EXPORT int ql_init(int type) {
    struct ggml_init_params ip = {1 << 20, NULL, false};
    ggml_free(ggml_init(ip));  // fills ggml's fp16 tables
    ggml_quantize_init((enum ggml_type)type);
    return 0;
}

EXPORT size_t ql_row_size(int type, int64_t nc) { return ggml_row_size((enum ggml_type)type, nc); }

// src [nr][nc] -> dst (nr rows of ql_row_size bytes) and, if deq, its dequantization [nr][nc]
EXPORT size_t ql_quantize(int type, const float *src, void *dst, int64_t nr, int64_t nc, const float *imat,
                          float *deq) {
    const enum ggml_type t = (enum ggml_type)type;
    const size_t n = ggml_quantize_chunk(t, src, dst, 0, nr, nc, imat, NULL);
    if (deq) {
        ggml_type_traits_t tt = ggml_internal_get_type_traits(t);
        const size_t rb = ggml_row_size(t, nc);
        for (int64_t r = 0; r < nr; r++) tt.to_float((const char *)dst + rb * (size_t)r, deq + r * nc, nc);
    }
    return n;
}

// src (nr rows of ql_row_size bytes) -> dst [nr][nc]
EXPORT void ql_dequantize(int type, const void *src, float *dst, int64_t nr, int64_t nc) {
    const enum ggml_type t = (enum ggml_type)type;
    ggml_type_traits_t tt = ggml_internal_get_type_traits(t);
    const size_t rb = ggml_row_size(t, nc);
    for (int64_t r = 0; r < nr; r++) tt.to_float((const char *)src + rb * (size_t)r, dst + r * nc, nc);
}
