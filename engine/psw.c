#include "psw.h"

#include <stdio.h>
#include <string.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

_Static_assert(sizeof(psw_hparams) == 400, "psw_hparams layout");
_Static_assert(sizeof(psw_header) == 472, "psw_header layout");
_Static_assert(sizeof(psw_tensor) == 152, "psw_tensor layout");

int psw_open(psw_file *f, const char *path) {
    memset(f, 0, sizeof(*f));
    HANDLE fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (fh == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "psw: cannot open %s\n", path);
        return -1;
    }
    LARGE_INTEGER sz;
    GetFileSizeEx(fh, &sz);
    HANDLE mh = CreateFileMappingA(fh, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mh) {
        fprintf(stderr, "psw: CreateFileMapping failed (%lu)\n", GetLastError());
        CloseHandle(fh);
        return -1;
    }
    const uint8_t *base = (const uint8_t *)MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        fprintf(stderr, "psw: MapViewOfFile failed (%lu)\n", GetLastError());
        CloseHandle(mh);
        CloseHandle(fh);
        return -1;
    }
    f->base = base;
    f->size = (uint64_t)sz.QuadPart;
    f->file_handle = fh;
    f->map_handle = mh;
    f->hdr = (const psw_header *)base;
    if (f->hdr->magic != PSW_MAGIC || f->hdr->version != PSW_VERSION) {
        fprintf(stderr, "psw: %s is not a version %d .psw file\n", path, PSW_VERSION);
        psw_close(f);
        return -1;
    }
    f->tensors = (const psw_tensor *)(base + f->hdr->tensors_offset);
    return 0;
}

void psw_close(psw_file *f) {
    if (f->base) UnmapViewOfFile(f->base);
    if (f->map_handle) CloseHandle(f->map_handle);
    if (f->file_handle) CloseHandle(f->file_handle);
    memset(f, 0, sizeof(*f));
}

const psw_tensor *psw_find(const psw_file *f, const char *name) {
    for (uint32_t i = 0; i < f->hdr->n_tensors; i++) {
        if (strcmp(f->tensors[i].name, name) == 0) return &f->tensors[i];
    }
    return NULL;
}

const void *psw_data(const psw_file *f, const psw_tensor *t) { return f->base + t->offset; }

int psw_lock_hot(const psw_file *f) {
    const SIZE_T hot = (SIZE_T)f->hdr->hot_size;
    SIZE_T mn, mx;
    GetProcessWorkingSetSize(GetCurrentProcess(), &mn, &mx);
    const SIZE_T want_min = hot + ((SIZE_T)512 << 20);
    const SIZE_T want_max = (mx > want_min + ((SIZE_T)1 << 30)) ? mx : want_min + ((SIZE_T)1 << 30);
    if (!SetProcessWorkingSetSizeEx(GetCurrentProcess(), want_min, want_max, QUOTA_LIMITS_HARDWS_MIN_DISABLE)) {
        fprintf(stderr, "psw: SetProcessWorkingSetSizeEx failed (%lu)\n", GetLastError());
        return -1;
    }
    if (!VirtualLock((LPVOID)(f->base + f->hdr->hot_offset), hot)) {
        fprintf(stderr, "psw: VirtualLock of %.2f GB failed (%lu)\n", hot / 1e9, GetLastError());
        return -1;
    }
    return 0;
}
