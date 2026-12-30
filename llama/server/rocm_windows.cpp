#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>

namespace {
namespace fs = std::filesystem;

// Keep both modules loaded so ggml-hip's imports and HIP's delayed COMGR
// lookup reuse the selected pair instead of searching System32 before PATH.
void preload(const fs::path & path) {
    HMODULE module = LoadLibraryExW(path.c_str(), nullptr,
                                   LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!module) {
        const DWORD error = GetLastError();
        std::fprintf(stderr, "llama-server: failed to load %s (error %lu)\n", path.u8string().c_str(), error);
        std::exit(EXIT_FAILURE);
    }

    const wchar_t * debug = _wgetenv(L"OLLAMA_DEBUG");
    if (debug && (_wtoi(debug) > 0 || !_wcsicmp(debug, L"true") || !_wcsicmp(debug, L"t"))) {
        wchar_t loaded[32768];
        const DWORD n = GetModuleFileNameW(module, loaded, ARRAYSIZE(loaded));
        if (n && n < ARRAYSIZE(loaded)) {
            std::fprintf(stderr, "llama-server: loaded Windows ROCm DLL %s\n", fs::path(loaded).u8string().c_str());
        }
    }
}

// Linked into the executable so this runs before main calls llama_server.
struct rocm_init {
    rocm_init() {
        const wchar_t * selected = _wgetenv(L"OLLAMA_ROCM_HIP");
        const wchar_t * backend = _wgetenv(L"GGML_BACKEND_PATH");
        if (!selected || !*selected || !backend) {
            return;
        }

        // Accept only known HIP names beside the selected backend or in System32.
        const fs::path ggml(backend);
        const fs::path hip(selected);
        const auto name = ggml.filename();
        if (!ggml.is_absolute() || !hip.is_absolute() ||
            (_wcsicmp(name.c_str(), L"ggml-hip.dll") && _wcsicmp(name.c_str(), L"libggml-hip.dll"))) {
            return;
        }

        const auto dir = hip.parent_path();
        if (_wcsicmp(dir.c_str(), ggml.parent_path().c_str())) {
            wchar_t system[MAX_PATH];
            const UINT n = GetSystemDirectoryW(system, ARRAYSIZE(system));
            if (!n || n >= ARRAYSIZE(system) || _wcsicmp(dir.c_str(), system)) {
                return;
            }
        }

        static const struct { const wchar_t * hip; const wchar_t * comgr; } dlls[] = {
            {L"amdhip64_7.dll", L"amd_comgr_3.dll"},
            {L"amdhip64_6.dll", L"amd_comgr_2.dll"},
            {L"amdhip64.dll",   L"amd_comgr.dll"},
        };
        for (const auto & dll : dlls) {
            if (hip.filename() == dll.hip) {
                preload(hip);
                preload(dir / dll.comgr);
                return;
            }
        }
    }
} init;
} // namespace
