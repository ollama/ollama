#!/bin/sh
# This script installs Ollama on Linux and macOS.
# It detects the current operating system architecture and installs the appropriate version of Ollama.

# Wrap script in main function so that a truncated partial download doesn't end
# up executing half a script.
main() {

set -eu

red="$( (/usr/bin/tput bold || :; /usr/bin/tput setaf 1 || :) 2>&-)"
plain="$( (/usr/bin/tput sgr0 || :) 2>&-)"

status() { echo ">>> $*" >&2; }
error() { echo "${red}ERROR:${plain} $*"; exit 1; }
warning() { echo "${red}WARNING:${plain} $*"; }

TEMP_DIR=$(mktemp -d)
cleanup() { rm -rf $TEMP_DIR; }
trap cleanup EXIT

available() { command -v $1 >/dev/null; }
require() {
    local MISSING=''
    for TOOL in $*; do
        if ! available $TOOL; then
            MISSING="$MISSING $TOOL"
        fi
    done

    echo $MISSING
}

OS="$(uname -s)"
ARCH=$(uname -m)
case "$ARCH" in
    x86_64) ARCH="amd64" ;;
    aarch64|arm64) ARCH="arm64" ;;
    *) error "Unsupported architecture: $ARCH" ;;
esac

if [ -n "${OLLAMA_VERSION:-}" ]; then
    DOWNLOAD_PARAM="?version=$OLLAMA_VERSION"
else
    case "${OLLAMA_CHANNEL:-stable}" in
        stable) DOWNLOAD_PARAM="" ;;
        preview) DOWNLOAD_PARAM="?channel=preview" ;;
        *) error "Unsupported release channel: $OLLAMA_CHANNEL" ;;
    esac
fi

###########################################
# macOS
###########################################

if [ "$OS" = "Darwin" ]; then
    NEEDS=$(require curl unzip)
    if [ -n "$NEEDS" ]; then
        status "ERROR: The following tools are required but missing:"
        for NEED in $NEEDS; do
            echo "  - $NEED"
        done
        exit 1
    fi

    DOWNLOAD_URL="https://ollama.com/download/Ollama-darwin.zip${DOWNLOAD_PARAM}"

    if pgrep -x Ollama >/dev/null 2>&1; then
        status "Stopping running Ollama instance..."
        pkill -x Ollama 2>/dev/null || true
        sleep 2
    fi

    if [ -d "/Applications/Ollama.app" ]; then
        status "Removing existing Ollama installation..."
        rm -rf "/Applications/Ollama.app"
    fi

    status "Downloading Ollama for macOS..."
    curl --fail --show-error --location --progress-bar \
        -o "$TEMP_DIR/Ollama-darwin.zip" "$DOWNLOAD_URL"

    status "Installing Ollama to /Applications..."
    unzip -q "$TEMP_DIR/Ollama-darwin.zip" -d "$TEMP_DIR"
    mv "$TEMP_DIR/Ollama.app" "/Applications/"

    if [ ! -L "/usr/local/bin/ollama" ] || [ "$(readlink "/usr/local/bin/ollama")" != "/Applications/Ollama.app/Contents/Resources/ollama" ]; then
        status "Adding 'ollama' command to PATH (may require password)..."
        mkdir -p "/usr/local/bin" 2>/dev/null || sudo mkdir -p "/usr/local/bin"
        ln -sf "/Applications/Ollama.app/Contents/Resources/ollama" "/usr/local/bin/ollama" 2>/dev/null || \
            sudo ln -sf "/Applications/Ollama.app/Contents/Resources/ollama" "/usr/local/bin/ollama"
    fi

    if [ -z "${OLLAMA_NO_START:-}" ]; then
        status "Starting Ollama..."
        open "/Applications/Ollama.app" --args hidden
    fi

    status "Install complete. You can now run 'ollama'."
    exit 0
fi

###########################################
# Linux
###########################################

[ "$OS" = "Linux" ] || error 'This script is intended to run on Linux and macOS only.'

IS_WSL2=false

KERN=$(uname -r)
case "$KERN" in
    *icrosoft*WSL2 | *icrosoft*wsl2) IS_WSL2=true;;
    *icrosoft) error "Microsoft WSL1 is not currently supported. Please use WSL2 with 'wsl --set-version <distro> 2'" ;;
    *) ;;
esac

SUDO=
if [ "$(id -u)" -ne 0 ]; then
    # Running as root, no need for sudo
    if ! available sudo; then
        error "This script requires superuser permissions. Please re-run as root."
    fi

    SUDO="sudo"
fi

NEEDS=$(require curl awk grep sed tee xargs)
if [ -n "$NEEDS" ]; then
    status "ERROR: The following tools are required but missing:"
    for NEED in $NEEDS; do
        echo "  - $NEED"
    done
    exit 1
fi

# Function to download and extract with fallback from zst to tgz
download_and_extract() {
    local url_base="$1"
    local dest_dir="$2"
    local filename="$3"

    # Check if .tar.zst is available
    if curl --fail --silent --head --location "${url_base}/${filename}.tar.zst${DOWNLOAD_PARAM}" >/dev/null 2>&1; then
        # zst file exists - check if we have zstd tool
        if ! available zstd; then
            error "This version requires zstd for extraction. Please install zstd and try again:
  - Debian/Ubuntu: sudo apt-get install zstd
  - RHEL/CentOS/Fedora: sudo dnf install zstd
  - Arch: sudo pacman -S zstd"
        fi

        status "Downloading ${filename}.tar.zst"
        curl --fail --show-error --location --progress-bar \
            "${url_base}/${filename}.tar.zst${DOWNLOAD_PARAM}" | \
            zstd -d | $SUDO tar -xf - -C "${dest_dir}"
        return 0
    fi

    # Fall back to .tgz for older versions
    status "Downloading ${filename}.tgz"
    curl --fail --show-error --location --progress-bar \
        "${url_base}/${filename}.tgz${DOWNLOAD_PARAM}" | \
        $SUDO tar -xzf - -C "${dest_dir}"
}

for BINDIR in /usr/local/bin /usr/bin /bin; do
    echo $PATH | grep -q $BINDIR && break || continue
done
OLLAMA_INSTALL_DIR=$(dirname ${BINDIR})

if [ -d "$OLLAMA_INSTALL_DIR/lib/ollama" ] ; then
    status "Cleaning up old version at $OLLAMA_INSTALL_DIR/lib/ollama"
    $SUDO rm -rf "$OLLAMA_INSTALL_DIR/lib/ollama"
fi
status "Installing ollama to $OLLAMA_INSTALL_DIR"
$SUDO install -o0 -g0 -m755 -d $BINDIR
$SUDO install -o0 -g0 -m755 -d "$OLLAMA_INSTALL_DIR/lib/ollama"
download_and_extract "https://ollama.com/download" "$OLLAMA_INSTALL_DIR" "ollama-linux-${ARCH}"

if [ "$OLLAMA_INSTALL_DIR/bin/ollama" != "$BINDIR/ollama" ] ; then
    status "Making ollama accessible in the PATH in $BINDIR"
    $SUDO ln -sf "$OLLAMA_INSTALL_DIR/ollama" "$BINDIR/ollama"
fi

# Check for NVIDIA JetPack systems with additional downloads
if [ -f /etc/nv_tegra_release ] ; then
    if grep R36 /etc/nv_tegra_release > /dev/null ; then
        download_and_extract "https://ollama.com/download" "$OLLAMA_INSTALL_DIR" "ollama-linux-${ARCH}-jetpack6"
    else
        warning "Unsupported JetPack version detected.  GPU may not be supported"
    fi
fi

install_success() {
    status 'The Ollama API is now available at 127.0.0.1:11434.'
    status 'Install complete. Run "ollama" from the command line.'
}
trap install_success EXIT

# Everything from this point onwards is optional.

configure_systemd() {
    if ! id ollama >/dev/null 2>&1; then
        status "Creating ollama user..."
        $SUDO useradd -r -s /bin/false -U -m -d /usr/share/ollama ollama
    fi
    if getent group render >/dev/null 2>&1; then
        status "Adding ollama user to render group..."
        $SUDO usermod -a -G render ollama
    fi
    if getent group video >/dev/null 2>&1; then
        status "Adding ollama user to video group..."
        $SUDO usermod -a -G video ollama
    fi

    status "Adding current user to ollama group..."
    $SUDO usermod -a -G ollama $(whoami)

    status "Creating ollama systemd service..."
    cat <<EOF | $SUDO tee /etc/systemd/system/ollama.service >/dev/null
[Unit]
Description=Ollama Service
After=network-online.target

[Service]
ExecStart=$BINDIR/ollama serve
User=ollama
Group=ollama
Restart=always
RestartSec=3
Environment="PATH=$PATH"

[Install]
WantedBy=default.target
EOF
    SYSTEMCTL_RUNNING="$(systemctl is-system-running || true)"
    case $SYSTEMCTL_RUNNING in
        running|degraded)
            status "Enabling and starting ollama service..."
            $SUDO systemctl daemon-reload
            $SUDO systemctl enable ollama

            start_service() { $SUDO systemctl restart ollama; }
            trap start_service EXIT
            ;;
        *)
            warning "systemd is not running"
            if [ "$IS_WSL2" = true ]; then
                warning "see https://learn.microsoft.com/en-us/windows/wsl/systemd#how-to-enable-systemd to enable it"
            fi
            ;;
    esac
}

if available systemctl; then
    configure_systemd
fi

# WSL2 only supports GPUs via nvidia passthrough
# so check for nvidia-smi to determine if GPU is available
if [ "$IS_WSL2" = true ]; then
    if available nvidia-smi && [ -n "$(nvidia-smi | grep -o "CUDA Version: [0-9]*\.[0-9]*")" ]; then
        status "Nvidia GPU detected."
    fi
    install_success
    exit 0
fi

# Don't attempt to install drivers on Jetson systems
if [ -f /etc/nv_tegra_release ] ; then
    status "NVIDIA JetPack ready."
    install_success
    exit 0
fi

# Install GPU dependencies on Linux
if ! available lspci && ! available lshw; then
    warning "Unable to detect NVIDIA/AMD GPU. Install lspci or lshw to automatically detect and install GPU dependencies."
    exit 0
fi

check_gpu() {
    # Look for devices based on vendor ID for NVIDIA and AMD
    case $1 in
        lspci)
            case $2 in
                nvidia) available lspci && lspci -d '10de:' | grep -q 'NVIDIA' || return 1 ;;
                amdgpu) available lspci && lspci -d '1002:' | grep -q 'AMD' || return 1 ;;
            esac ;;
        lshw)
            case $2 in
                nvidia) available lshw && $SUDO lshw -c display -numeric -disable network | grep -q 'vendor: .* \[10DE\]' || return 1 ;;
                amdgpu) available lshw && $SUDO lshw -c display -numeric -disable network | grep -q 'vendor: .* \[1002\]' || return 1 ;;
            esac ;;
        nvidia-smi) available nvidia-smi || return 1 ;;
    esac
}

if check_gpu nvidia-smi; then
    status "NVIDIA GPU installed."
    exit 0
fi

if ! check_gpu lspci nvidia && ! check_gpu lshw nvidia && ! check_gpu lspci amdgpu && ! check_gpu lshw amdgpu; then
    install_success
    warning "No NVIDIA/AMD GPU detected. Ollama will run in CPU-only mode."
    exit 0
fi

if check_gpu lspci amdgpu || check_gpu lshw amdgpu; then
    download_and_extract "https://ollama.com/download" "$OLLAMA_INSTALL_DIR" "ollama-linux-${ARCH}-rocm"

    install_success
    status "AMD GPU ready."
    exit 0
fi

CUDA_REPO_ERR_MSG="NVIDIA GPU detected, but your OS and Architecture are not supported by NVIDIA.  Please install the CUDA driver manually https://docs.nvidia.com/cuda/cuda-installation-guide-linux/"
# ref: https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#rhel-7-centos-7
# ref: https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#rhel-8-rocky-8
# ref: https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#rhel-9-rocky-9
# ref: https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#fedora
install_cuda_driver_yum() {
    status 'Installing NVIDIA repository...'
    
    case $PACKAGE_MANAGER in
        yum)
            $SUDO $PACKAGE_MANAGER -y install yum-utils
            if curl -I --silent --fail --location "https://developer.download.nvidia.com/compute/cuda/repos/$1$2/$(uname -m | sed -e 's/aarch64/sbsa/')/cuda-$1$2.repo" >/dev/null ; then
                $SUDO $PACKAGE_MANAGER-config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/$1$2/$(uname -m | sed -e 's/aarch64/sbsa/')/cuda-$1$2.repo
            else
                error $CUDA_REPO_ERR_MSG
            fi
            ;;
        dnf)
            if curl -I --silent --fail --location "https://developer.download.nvidia.com/compute/cuda/repos/$1$2/$(uname -m | sed -e 's/aarch64/sbsa/')/cuda-$1$2.repo" >/dev/null ; then
                $SUDO $PACKAGE_MANAGER config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/$1$2/$(uname -m | sed -e 's/aarch64/sbsa/')/cuda-$1$2.repo
            else
                error $CUDA_REPO_ERR_MSG
            fi
            ;;
    esac

    case $1 in
        rhel)
            status 'Installing EPEL repository...'
            # EPEL is required for third-party dependencies such as dkms and libvdpau
            $SUDO $PACKAGE_MANAGER -y install https://dl.fedoraproject.org/pub/epel/epel-release-latest-$2.noarch.rpm || true
            ;;
    esac

    status 'Installing CUDA driver...'

    if [ "$1" = 'centos' ] || [ "$1$2" = 'rhel7' ]; then
        $SUDO $PACKAGE_MANAGER -y install nvidia-driver-latest-dkms
    fi

    $SUDO $PACKAGE_MANAGER -y install cuda-drivers
}

# Enable Debian's contrib component only for active deb sources that provide
# main without already enabling contrib, avoiding duplicate apt warnings.
enable_debian_contrib() {
    local apt_sources_list="${1:-/etc/apt/sources.list}"
    local apt_sources_dir="${2:-/etc/apt/sources.list.d}"
    local debian_sources="$apt_sources_dir/debian.sources"
    local contrib_list="$apt_sources_dir/contrib.list"
    local contrib_sources="$apt_sources_dir/contrib.sources"
    local contrib_tmp
    local existing_contrib
    local tmp_contrib_list
    local tmp_contrib_sources
    local f
    local wrote=false
    local list_awk
    local sources_awk

    contrib_tmp=$(mktemp -d "${TEMP_DIR:-/tmp}/ollama-contrib.XXXXXX")
    existing_contrib="$contrib_tmp/existing_contrib"
    tmp_contrib_list="$contrib_tmp/contrib.list"
    tmp_contrib_sources="$contrib_tmp/contrib.sources"
    : > "$existing_contrib"
    : > "$tmp_contrib_list"
    : > "$tmp_contrib_sources"

    # POSIX awk parsers reused for both pass 1 (collect) and pass 2 (emit).
    list_awk='
    BEGIN {
        if (existing_file != "") {
            while ((getline line < existing_file) > 0) existing[line] = 1
            close(existing_file)
        }
    }
    function norm_uri(u) {
        sub(/\/+$/, "", u)
        return u
    }
    {
        line = $0
        sub(/^[[:space:]]+/, "", line)
        if (line == "" || substr(line, 1, 1) == "#") next
        if (line !~ /^deb[[:space:]]/) next
        sub(/^deb[[:space:]]+/, "", line)
        opt = ""
        if (substr(line, 1, 1) == "[") {
            end = index(line, "]")
            if (end == 0) next
            opt = substr(line, 1, end) " "
            line = substr(line, end + 1)
            sub(/^[[:space:]]+/, "", line)
        }
        n = split(line, toks, /[[:space:]]+/)
        ntoks = 0
        for (i = 1; i <= n; i++) {
            if (substr(toks[i], 1, 1) == "#") break
            ntoks++
        }
        if (ntoks < 3) next
        has_main = 0
        has_contrib = 0
        for (i = 3; i <= ntoks; i++) {
            if (toks[i] == "main") has_main = 1
            if (toks[i] == "contrib") has_contrib = 1
        }
        key = norm_uri(toks[1]) "\t" toks[2]
        if (mode == "collect") {
            if (has_contrib) print key
        } else if (has_main && !has_contrib && !(key in existing)) {
            existing[key] = 1
            print "deb " opt toks[1] " " toks[2] " contrib"
        }
    }'

    sources_awk='
    BEGIN {
        if (existing_file != "") {
            while ((getline line < existing_file) > 0) existing[line] = 1
            close(existing_file)
        }
        emitted = 0
    }
    function trim(s) {
        sub(/^[[:space:]]+/, "", s)
        sub(/[[:space:]]+$/, "", s)
        return s
    }
    function norm_uri(u) {
        sub(/\/+$/, "", u)
        return u
    }
    function reset_stanza() {
        types_val = ""
        uris_val = ""
        suites_val = ""
        comps_val = ""
        enabled_val = ""
        other_count = 0
        cur_key = ""
    }
    function flush_stanza(    en, nt, nu, ns, nc, i, j, k, has_deb, has_main, has_contrib, t, u, s, c, missing, key) {
        en = tolower(trim(enabled_val))
        if (en == "no" || en == "false" || en == "0") { reset_stanza(); return }
        has_deb = 0
        nt = split(trim(types_val), t, /[[:space:]]+/)
        for (i = 1; i <= nt; i++) {
            if (t[i] == "deb") has_deb = 1
        }
        has_main = 0
        has_contrib = 0
        nc = split(trim(comps_val), c, /[[:space:]]+/)
        for (i = 1; i <= nc; i++) {
            if (c[i] == "main") has_main = 1
            if (c[i] == "contrib") has_contrib = 1
        }
        nu = split(trim(uris_val), u, /[[:space:]]+/)
        ns = split(trim(suites_val), s, /[[:space:]]+/)
        if (mode == "collect") {
            if (has_deb && has_contrib) {
                for (i = 1; i <= nu; i++) {
                    for (j = 1; j <= ns; j++) print norm_uri(u[i]) "\t" s[j]
                }
            }
        } else if (has_deb && has_main && !has_contrib) {
            for (i = 1; i <= nu; i++) {
                missing = ""
                for (j = 1; j <= ns; j++) {
                    key = norm_uri(u[i]) "\t" s[j]
                    if (!(key in existing)) {
                        existing[key] = 1
                        missing = (missing == "" ? s[j] : missing " " s[j])
                    }
                }
                if (missing != "") {
                    if (emitted) print ""
                    emitted = 1
                    print "Types: deb"
                    print "URIs: " u[i]
                    print "Suites: " missing
                    print "Components: contrib"
                    for (k = 1; k <= other_count; k++) print other_lines[k]
                }
            }
        }
        reset_stanza()
    }
    FNR == 1 { flush_stanza() }
    /^[[:space:]]*$/ { flush_stanza(); next }
    /^#/ { next }
    /^[[:space:]]+[^[:space:]]/ {
        val = trim($0)
        if (cur_key == "types") types_val = types_val " " val
        else if (cur_key == "uris") uris_val = uris_val " " val
        else if (cur_key == "suites") suites_val = suites_val " " val
        else if (cur_key == "components") comps_val = comps_val " " val
        else if (cur_key == "enabled") enabled_val = enabled_val " " val
        else if (mode == "emit" && other_count > 0) other_lines[other_count] = other_lines[other_count] "\n" $0
        next
    }
    {
        colon = index($0, ":")
        if (colon == 0) next
        cur_key = tolower(substr($0, 1, colon - 1))
        val = trim(substr($0, colon + 1))
        if (cur_key == "types") types_val = val
        else if (cur_key == "uris") uris_val = val
        else if (cur_key == "suites") suites_val = val
        else if (cur_key == "components") comps_val = val
        else if (cur_key == "enabled") enabled_val = val
        else if (mode == "emit") other_lines[++other_count] = $0
    }
    END { flush_stanza() }'

    # Pass 1: collect active (uri, suite) pairs that already enable contrib,
    # excluding the generated contrib.list/contrib.sources so re-runs stay clean.
    set --
    [ -f "$apt_sources_list" ] && set -- "$@" "$apt_sources_list"
    for f in "$apt_sources_dir"/*.list; do
        [ -f "$f" ] || continue
        [ "${f##*/}" = "contrib.list" ] && continue
        set -- "$@" "$f"
    done
    if [ "$#" -gt 0 ]; then
        awk -v mode=collect -v existing_file="" "$list_awk" "$@" >> "$existing_contrib"
    fi

    set --
    for f in "$apt_sources_dir"/*.sources; do
        [ -f "$f" ] || continue
        [ "${f##*/}" = "contrib.sources" ] && continue
        set -- "$@" "$f"
    done
    if [ "$#" -gt 0 ]; then
        awk -v mode=collect -v existing_file="" "$sources_awk" "$@" >> "$existing_contrib"
    fi

    # Pass 2: emit only missing contrib entries for active deb main sources.
    if [ -f "$apt_sources_list" ]; then
        awk -v mode=emit -v existing_file="$existing_contrib" "$list_awk" "$apt_sources_list" > "$tmp_contrib_list"
    fi
    if [ -f "$debian_sources" ]; then
        awk -v mode=emit -v existing_file="$existing_contrib" "$sources_awk" "$debian_sources" > "$tmp_contrib_sources"
    fi

    if [ -s "$tmp_contrib_list" ]; then
        if [ "$wrote" = false ]; then
            status 'Enabling contrib sources...'
            wrote=true
        fi
        ${SUDO:-} tee "$contrib_list" < "$tmp_contrib_list" > /dev/null
    fi
    if [ -s "$tmp_contrib_sources" ]; then
        if [ "$wrote" = false ]; then
            status 'Enabling contrib sources...'
            wrote=true
        fi
        ${SUDO:-} tee "$contrib_sources" < "$tmp_contrib_sources" > /dev/null
    fi

    rm -rf "$contrib_tmp"
}

# ref: https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#ubuntu
# ref: https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#debian
install_cuda_driver_apt() {
    status 'Installing NVIDIA repository...'
    if curl -I --silent --fail --location "https://developer.download.nvidia.com/compute/cuda/repos/$1$2/$(uname -m | sed -e 's/aarch64/sbsa/')/cuda-keyring_1.1-1_all.deb" >/dev/null ; then
        curl -fsSL -o $TEMP_DIR/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/$1$2/$(uname -m | sed -e 's/aarch64/sbsa/')/cuda-keyring_1.1-1_all.deb
    else
        error $CUDA_REPO_ERR_MSG
    fi

    case $1 in
        debian)
            enable_debian_contrib
            ;;
    esac

    status 'Installing CUDA driver...'
    $SUDO dpkg -i $TEMP_DIR/cuda-keyring.deb
    $SUDO apt-get update

    [ -n "$SUDO" ] && SUDO_E="$SUDO -E" || SUDO_E=
    DEBIAN_FRONTEND=noninteractive $SUDO_E apt-get -y install cuda-drivers -q
}

if [ ! -f "/etc/os-release" ]; then
    error "Unknown distribution. Skipping CUDA installation."
fi

. /etc/os-release

OS_NAME=$ID
OS_VERSION=$VERSION_ID

PACKAGE_MANAGER=
for PACKAGE_MANAGER in dnf yum apt-get; do
    if available $PACKAGE_MANAGER; then
        break
    fi
done

if [ -z "$PACKAGE_MANAGER" ]; then
    error "Unknown package manager. Skipping CUDA installation."
fi

if ! check_gpu nvidia-smi || [ -z "$(nvidia-smi | grep -o "CUDA Version: [0-9]*\.[0-9]*")" ]; then
    case $OS_NAME in
        centos|rhel) install_cuda_driver_yum 'rhel' $(echo $OS_VERSION | cut -d '.' -f 1) ;;
        rocky) install_cuda_driver_yum 'rhel' $(echo $OS_VERSION | cut -c1) ;;
        fedora) [ $OS_VERSION -lt '39' ] && install_cuda_driver_yum $OS_NAME $OS_VERSION || install_cuda_driver_yum $OS_NAME '39';;
        amzn) install_cuda_driver_yum 'fedora' '37' ;;
        debian) install_cuda_driver_apt $OS_NAME $OS_VERSION ;;
        ubuntu) install_cuda_driver_apt $OS_NAME $(echo $OS_VERSION | sed 's/\.//') ;;
        *) exit ;;
    esac
fi

if ! lsmod | grep -q nvidia || ! lsmod | grep -q nvidia_uvm; then
    KERNEL_RELEASE="$(uname -r)"
    case $OS_NAME in
        rocky) $SUDO $PACKAGE_MANAGER -y install kernel-devel kernel-headers ;;
        centos|rhel|amzn) $SUDO $PACKAGE_MANAGER -y install kernel-devel-$KERNEL_RELEASE kernel-headers-$KERNEL_RELEASE ;;
        fedora) $SUDO $PACKAGE_MANAGER -y install kernel-devel-$KERNEL_RELEASE ;;
        debian|ubuntu) $SUDO apt-get -y install linux-headers-$KERNEL_RELEASE ;;
        *) exit ;;
    esac

    NVIDIA_CUDA_VERSION=$($SUDO dkms status | awk -F: '/added/ { print $1 }')
    if [ -n "$NVIDIA_CUDA_VERSION" ]; then
        $SUDO dkms install $NVIDIA_CUDA_VERSION
    fi

    if lsmod | grep -q nouveau; then
        status 'Reboot to complete NVIDIA CUDA driver install.'
        exit 0
    fi

    $SUDO modprobe nvidia
    $SUDO modprobe nvidia_uvm
fi

# make sure the NVIDIA modules are loaded on boot with nvidia-persistenced
if available nvidia-persistenced; then
    $SUDO touch /etc/modules-load.d/nvidia.conf
    MODULES="nvidia nvidia-uvm"
    for MODULE in $MODULES; do
        if ! grep -qxF "$MODULE" /etc/modules-load.d/nvidia.conf; then
            echo "$MODULE" | $SUDO tee -a /etc/modules-load.d/nvidia.conf > /dev/null
        fi
    done
fi

status "NVIDIA GPU ready."
install_success
}

main
