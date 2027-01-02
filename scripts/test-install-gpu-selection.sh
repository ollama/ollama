#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
INSTALL_SH=${INSTALL_SH:-"$SCRIPT_DIR/install.sh"}
TEST_DIR=$(mktemp -d)
trap '[ "${OLLAMA_TEST_KEEP:-0}" = 1 ] || rm -rf "$TEST_DIR"' EXIT
STUBS="$TEST_DIR/stubs"
STUBS_NO_SMI="$TEST_DIR/stubs-no-smi"
LOG="$TEST_DIR/calls.log"
mkdir -p "$STUBS"

cat > "$STUBS/uname" <<'EOF'
#!/bin/sh
case "$1" in
    -s) echo Linux ;;
    -m) echo x86_64 ;;
    -r) echo 6.8.0-generic ;;
    *) echo unknown ;;
esac
EOF

cat > "$STUBS/id" <<'EOF'
#!/bin/sh
[ "$1" = "-u" ] && { echo 0; exit 0; }
exit 1
EOF

cat > "$STUBS/curl" <<'EOF'
#!/bin/sh
url=
for arg in "$@"; do
    case "$arg" in
        http*) url=$arg ;;
    esac
done
printf '%s\n' "curl $*" >> "$OLLAMA_TEST_LOG"
case "$*" in
    *--head*)
        case "$url" in
            *cuda-keyring*) exit 0 ;;
            *) exit 1 ;;
        esac ;;
esac
exit 0
EOF

cat > "$STUBS/lspci" <<'EOF'
#!/bin/sh
[ "${OLLAMA_TEST_LSPCI_FAIL:-0}" = 1 ] && exit 1
case "$*" in
    *10de*) case "${OLLAMA_TEST_GPUS:-}" in *nvidia*) echo 'NVIDIA Corporation device' ;; esac ;;
    *1002*) case "${OLLAMA_TEST_GPUS:-}" in *amd*) echo 'AMD Radeon graphics' ;; esac ;;
esac
EOF

cat > "$STUBS/lshw" <<'EOF'
#!/bin/sh
case "${OLLAMA_TEST_GPUS:-}" in
    *nvidia*) echo '  *-display'; echo '       vendor: NVIDIA Corporation [10DE]' ;;
esac
case "${OLLAMA_TEST_GPUS:-}" in
    *amd*) echo '  *-display'; echo '       vendor: Advanced Micro Devices [1002]' ;;
esac
EOF

cat > "$STUBS/nvidia-smi" <<'EOF'
#!/bin/sh
[ "${OLLAMA_TEST_NVIDIA_SMI:-0}" = 1 ] || exit 1
echo 'CUDA Version: 12.0'
EOF

for stub in install tar lsmod dkms modprobe apt-get dpkg systemctl useradd usermod getent tee whoami ln rm; do
    cat > "$STUBS/$stub" <<'EOF'
#!/bin/sh
printf '%s\n' "$(basename "$0") $*" >> "$OLLAMA_TEST_LOG"
case "$(basename "$0")" in
    tar) cat > /dev/null ;;
esac
exit 0
EOF
done
chmod +x "$STUBS"/*
for tool in mktemp grep sed awk cat cut basename dirname xargs; do
    [ -e "$STUBS/$tool" ] && continue
    real=$(command -v "$tool" 2>/dev/null || true)
    [ -n "$real" ] && ln -s "$real" "$STUBS/$tool"
done
mkdir -p "$STUBS_NO_SMI"
for stub in "$STUBS"/*; do
    name=$(basename "$stub")
    [ "$name" = nvidia-smi ] || ln -s "$stub" "$STUBS_NO_SMI/$name"
done
printf 'ID=ubuntu\nVERSION_ID=24.04\n' > "$TEST_DIR/os-release"
sed "s#/etc/os-release#$TEST_DIR/os-release#g" "$INSTALL_SH" > "$TEST_DIR/install.sh"
chmod +x "$TEST_DIR/install.sh"
sh -n "$TEST_DIR/install.sh"

run_case() {
    name=$1
    gpus=$2
    smi=$3
    lspci_fail=$4
    : > "$LOG"
    stub_path=$STUBS_NO_SMI
    if [ "$smi" = 1 ]; then
        stub_path=$STUBS
    fi
    set +e
    env PATH="$stub_path" \
        OLLAMA_TEST_LOG="$LOG" \
        OLLAMA_TEST_GPUS="$gpus" \
        OLLAMA_TEST_NVIDIA_SMI="$smi" \
        OLLAMA_TEST_LSPCI_FAIL="$lspci_fail" \
        /bin/sh "$TEST_DIR/install.sh" > "$TEST_DIR/$name.out" 2>&1
    status=$?
    set -e
    CASE_STATUS=$status
    printf 'case %s exit=%s\n' "$name" "$status"
}

has() {
    grep -q -- "$2" "$1"
}

expect_has() {
    has "$1" "$2" || { echo "FAIL: expected $2 in $1"; cat "$1"; exit 1; }
}

expect_lacks() {
    if has "$1" "$2"; then
        echo "FAIL: unexpected $2 in $1"
        cat "$1"
        exit 1
    fi
    return 0
}

expect_exit_zero() {
    [ "$CASE_STATUS" -eq 0 ] || {
        echo "FAIL: installer exited $CASE_STATUS in $1"
        cat "$1"
        exit 1
    }
}

run_case mixed_lspci 'nvidia amd' 0 0
expect_exit_zero "$TEST_DIR/mixed_lspci.out"
expect_lacks "$LOG" '-rocm'
expect_has "$LOG" 'cuda-keyring'
expect_has "$LOG" 'cuda-drivers'

run_case mixed_lshw 'nvidia amd' 0 1
expect_exit_zero "$TEST_DIR/mixed_lshw.out"
expect_lacks "$LOG" '-rocm'
expect_has "$LOG" 'cuda-keyring'

run_case amd_only 'amd' 0 0
expect_exit_zero "$TEST_DIR/amd_only.out"
expect_has "$LOG" '-rocm'
expect_lacks "$LOG" 'cuda-keyring'

run_case working_nvidia 'nvidia amd' 1 0
expect_exit_zero "$TEST_DIR/working_nvidia.out"
expect_lacks "$LOG" '-rocm'
expect_lacks "$LOG" 'cuda-keyring'
expect_has "$TEST_DIR/working_nvidia.out" 'NVIDIA GPU installed.'

run_case no_gpu '' 0 0
expect_exit_zero "$TEST_DIR/no_gpu.out"
expect_lacks "$LOG" '-rocm'
expect_lacks "$LOG" 'cuda-keyring'
expect_has "$TEST_DIR/no_gpu.out" 'CPU-only mode.'

echo 'PASS: installer selects NVIDIA on mixed hosts without a driver'
