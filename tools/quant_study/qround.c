// qround TYPE NCOLS IN.f32 IMATRIX.f32|- OUT.f32
// Quantizes float32 rows with ik_llama.cpp's ggml (TYPE = ggml type id, imatrix = per-column importance or "-"),
// dequantizes them again and writes float32: the weights as the quantized model would see them. Used by
// rot_study.py and gptq_study.py (next to them as qround.exe). Build against a static CMake build of ik_llama.cpp's
// ggml (ggml.lib), in a vcvarsarm64 environment:
//   clang --target=arm64-pc-windows-msvc -O2 -D_CRT_SECURE_NO_WARNINGS -c qround.c -I <ik>/ggml/include
//   clang++ --target=arm64-pc-windows-msvc qround.o <ik>/build/ggml/src/ggml.lib -fuse-ld=lld -o qround.exe
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml.h"

static float *read_all(const char *path, long long *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    _fseeki64(f, 0, SEEK_END);
    *n = _ftelli64(f) / 4;
    _fseeki64(f, 0, SEEK_SET);
    float *p = malloc(sizeof(float) * (size_t)*n);
    fread(p, 4, (size_t)*n, f);
    fclose(f);
    return p;
}

int main(int argc, char **argv) {
    if (argc < 6) return 2;
    struct ggml_init_params ip = {1 << 20, NULL, false};
    ggml_free(ggml_init(ip));  // fills ggml's fp16 tables
    const enum ggml_type type = (enum ggml_type)atoi(argv[1]);
    const long long nc = atoll(argv[2]);
    long long n = 0, ni = 0;
    float *src = read_all(argv[3], &n);
    float *imat = strcmp(argv[4], "-") ? read_all(argv[4], &ni) : NULL;
    if (!src || (imat && ni != nc)) return 3;
    const long long nr = n / nc;
    const size_t rb = ggml_row_size(type, nc);
    void *q = malloc(rb * (size_t)nr);
    ggml_quantize_init(type);
    ggml_quantize_chunk(type, src, q, 0, nr, nc, imat, NULL);
    ggml_type_traits_t tt = ggml_internal_get_type_traits(type);
    for (long long r = 0; r < nr; r++) tt.to_float((const char *)q + rb * (size_t)r, src + r * nc, nc);
    FILE *fo = fopen(argv[5], "wb");
    fwrite(src, 4, (size_t)n, fo);
    fclose(fo);
    printf("%lld rows, %zu bytes per row\n", nr, rb);
    return 0;
}
