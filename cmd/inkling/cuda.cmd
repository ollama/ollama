@echo off
rem Run from the repository root with LLVM-MinGW and CUDA on PATH.
rem The toolkit's cuda.lib pulls in MSVC runtime libraries. Generate the
rem driver import library from the installed Windows driver instead.
setlocal
if not defined CUDA_PATH exit /b 1
set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
if not exist build\inkling-cuda\libcuda.dll.a (
    if not exist build\inkling-cuda mkdir build\inkling-cuda
    pushd build\inkling-cuda || exit /b 1
    gendef "%SystemRoot%\System32\nvcuda.dll" || exit /b 1
    findstr /v "LIBRARY" nvcuda.def > exports.def
    dlltool -D nvcuda.dll -d exports.def -l libcuda.dll.a -m i386:x86-64 || exit /b 1
    popd
)
set CGO_CXXFLAGS="-I%CUDA_PATH%/include" -O3
set CGO_LDFLAGS="-L%CD%/build/inkling-cuda" "-L%CUDA_PATH%/lib/x64"
%*
