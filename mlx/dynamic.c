#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "dynamic.h"

#include <stdio.h>
#include <stdlib.h>
#include <limits.h>

#ifdef _WIN32
#include <windows.h>
#include <string.h>

static void* mlx_dlopen(const char* path) {
    // Windows doesn't search the DLL's own directory for dependencies.
    char dir[MAX_PATH] = {0};
    strncpy(dir, path, MAX_PATH - 1);
    char* last_sep = NULL;
    for (char* p = dir; *p; p++) {
        if (*p == '\\' || *p == '/') last_sep = p;
    }
    if (last_sep) *last_sep = '\0';
    else dir[0] = '\0';

    if (dir[0]) SetDllDirectoryA(dir);
    void* h = (void*) LoadLibraryExA(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    SetDllDirectoryA(NULL);
    return h;
}

#define DLCLOSE(handle) FreeLibrary((HMODULE)(handle))
#else
#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <libgen.h>
#endif
#include <dlfcn.h>
static void* mlx_dlopen(const char* path) {
    return dlopen(path, RTLD_LAZY | RTLD_GLOBAL);
}
#define DLCLOSE(handle) dlclose(handle)
#endif

static int mlx_dynamic_open(mlx_dynamic_handle* handle, const char* path) {
    handle->ctx = mlx_dlopen(path);
    if (handle->ctx == NULL) {
        return 1;
    }
    return 0;
}

int mlx_dynamic_load(mlx_dynamic_handle* handle, const char *path) {
    return mlx_dynamic_open(handle, path);
}

static const char* mlx_module_path(void* address, char** path, void** module) {
#ifdef _WIN32
    HMODULE h;
    if (!address || !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)address, &h)) {
        return "resolve MLX module from address";
    }
    DWORD capacity = 256;
    for (;;) {
        wchar_t* filename = malloc((size_t)capacity * sizeof(wchar_t));
        if (!filename) return "allocate MLX module path";
        DWORD length = GetModuleFileNameW(h, filename, capacity);
        if (!length) {
            free(filename);
            return "resolve MLX module path";
        }
        if (length >= capacity) {
            free(filename);
            if (capacity > INT_MAX / 2) return "MLX module path too long";
            capacity *= 2;
            continue;
        }
        int bytes = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, filename, -1,
            NULL, 0, NULL, NULL);
        if (!bytes) {
            free(filename);
            return "convert MLX module path to UTF-8";
        }
        char* utf8 = malloc((size_t)bytes);
        if (!utf8) {
            free(filename);
            return "allocate MLX module path";
        }
        if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, filename, -1,
                utf8, bytes, NULL, NULL)) {
            free(filename);
            free(utf8);
            return "convert MLX module path to UTF-8";
        }
        free(filename);
        *path = utf8;
        *module = (void*)h;
        return NULL;
    }
#else
    Dl_info info;
    if (!address || !dladdr(address, &info) || !info.dli_fbase) {
        return "resolve MLX module from address";
    }
    if (!info.dli_fname || !info.dli_fname[0]) return "resolve MLX module path";
    *path = realpath(info.dli_fname, NULL);
    if (!*path) return "canonicalize MLX module path";
    *module = info.dli_fbase;
    return NULL;
#endif
}

const char* mlx_dynamic_library_paths(mlx_dynamic_handle handle, char** wrapper, char** core) {
    *wrapper = NULL;
    *core = NULL;
    if (!handle.ctx) return "MLX dynamic library not loaded";

    void* wrapper_module;
    const char* error = mlx_module_path(DLSYM(handle, "mlx_get_streams"), wrapper, &wrapper_module);
    if (error) return error;

#ifdef _WIN32
    SetLastError(0);
#else
    dlerror();
#endif
    void* bridge = DLSYM(handle, "mlx_core_anchor_v1");
    if (!bridge) {
#ifdef _WIN32
        if (GetLastError() == ERROR_PROC_NOT_FOUND) return NULL;
#else
        if (dlerror()) return NULL;
#endif
        return "invalid MLX core anchor symbol";
    }

    char* bridge_path = NULL;
    void* bridge_module;
    error = mlx_module_path(bridge, &bridge_path, &bridge_module);
    free(bridge_path);
    if (error) return error;
    if (bridge_module != wrapper_module) return "MLX core anchor belongs to a different module";

    void* anchor = ((void* (*)(void))bridge)();
    if (!anchor) return "MLX core anchor returned NULL";
    void* core_module;
    return mlx_module_path(anchor, core, &core_module);
}

void mlx_dynamic_unload(mlx_dynamic_handle* handle) {
    if (handle->ctx) {
        DLCLOSE(handle->ctx);
        handle->ctx = NULL;
    }
}
