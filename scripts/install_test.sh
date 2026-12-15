#!/bin/sh
set -eu

dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

mkdir -p "$dir/bundle/bin" "$dir/bundle/lib/ollama" "$dir/prefix/bin64" "$dir/prefix/lib64"
ln -s bin64 "$dir/prefix/bin"
ln -s lib64 "$dir/prefix/lib"
touch "$dir/bundle/bin/ollama" "$dir/bundle/lib/ollama/runner.so" "$dir/prefix/lib64/existing.so"
tar -czf "$dir/bundle.tgz" -C "$dir/bundle" .

sed -n '/^download_and_extract() {$/,/^}$/p' "$(dirname "$0")/install.sh" > "$dir/extract.sh"
. "$dir/extract.sh"
curl() {
    case " $* " in
        *' --head '*) return 1 ;;
        *) cat "$dir/bundle.tgz" ;;
    esac
}
status() { printf '%s\n' "$*"; }

SUDO='' DOWNLOAD_PARAM='' download_and_extract fixture "$dir/prefix" ollama-linux-amd64

if [ ! -L "$dir/prefix/lib" ] || [ "$(readlink "$dir/prefix/lib")" != lib64 ]; then
    printf '%s\n' 'Installer replaced lib -> lib64' >&2
    exit 1
fi
test -f "$dir/prefix/lib/existing.so"
test -f "$dir/prefix/lib/ollama/runner.so"
if [ ! -L "$dir/prefix/bin" ] || [ "$(readlink "$dir/prefix/bin")" != bin64 ]; then
    printf '%s\n' 'Installer replaced bin -> bin64' >&2
    exit 1
fi
test -f "$dir/prefix/bin/ollama"
