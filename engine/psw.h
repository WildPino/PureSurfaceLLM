// .psw: the PureSurface weight file. One file per model, memory-mapped read-only.
//
// Layout (all offsets absolute, little endian):
//   psw_header
//   psw_tensor[n_tensors]               at tensors_offset
//   vocab blob                          at vocab_offset: n_vocab x (u32 len, bytes)
//   hot region                          at hot_offset (page aligned): every tensor read for every token
//   cold region                         at cold_offset (64 KiB aligned): the expert tensors (*_exps.weight)
//
// Version 1 stores the quantized blocks exactly as in the source GGUF (a lossless copy), with tensors aligned to
// 64 bytes in the hot region and to 64 KiB in the cold region. Kernel-specific repacking will bump the version.
#pragma once
#include <stddef.h>
#include <stdint.h>

#define PSW_MAGIC 0x31575350u  // "PSW1"
#define PSW_VERSION 1
#define PSW_MAX_LAYERS 64
#define PSW_NAME_LEN 96

// Tensor types, numbered as in ggml so the converter can copy them through.
enum psw_type {
    PSW_F32 = 0,
    PSW_F16 = 1,
    PSW_Q4_0 = 2,
    PSW_Q8_0 = 8,
    PSW_Q5_K = 13,
    PSW_Q6_K = 14,
    PSW_IQ2_XS = 17,
    PSW_IQ3_XXS = 18,
    PSW_IQ4_NL = 20,
    PSW_IQ2_K = 137,   // ik_llama.cpp's numbering
    PSW_IQ2_KS = 145,  // ik_llama.cpp's numbering; each row starts with an fp16 scale
};

typedef struct {
    uint32_t n_layer, n_embd, n_head, n_ff;
    uint32_t n_expert, n_expert_used, n_ff_exp, n_vocab;
    uint32_t head_dim_swa, head_dim_full, swa_window, bos;
    uint32_t eos, eot, reserved0, reserved1;
    uint32_t n_head_kv[PSW_MAX_LAYERS];
    uint8_t is_swa[PSW_MAX_LAYERS];
    float rope_base, rope_base_swa, rms_eps, softcap;
} psw_hparams;  // 400 bytes

typedef struct {
    uint32_t magic, version, n_tensors, reserved;
    uint64_t tensors_offset, vocab_offset, vocab_size;
    uint64_t hot_offset, hot_size, cold_offset, cold_size;
    psw_hparams hp;
} psw_header;  // 472 bytes

typedef struct {
    char name[PSW_NAME_LEN];
    uint32_t type, n_dims;
    uint64_t ne[4];  // ne[0] is the contiguous dimension (row length), as in GGUF
    uint64_t offset, nbytes;
} psw_tensor;  // 152 bytes

typedef struct {
    const uint8_t *base;
    uint64_t size;
    const psw_header *hdr;
    const psw_tensor *tensors;
    void *file_handle, *map_handle;
} psw_file;

int psw_open(psw_file *f, const char *path);
void psw_close(psw_file *f);
const psw_tensor *psw_find(const psw_file *f, const char *name);  // NULL if absent
const void *psw_data(const psw_file *f, const psw_tensor *t);
// Pins the hot region in RAM (raises the working-set minimum, then VirtualLock). Returns 0 on success.
int psw_lock_hot(const psw_file *f);
