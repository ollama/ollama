#!/bin/sh
# usage: scripts/fetch_agent.sh [GOOS] [GOARCH]

set -eu

AGENT_VERSION=1.8.0

goos=${1:-$(go env GOOS)}
goarch=${2:-$(go env GOARCH)}

case "$goarch" in
amd64) arch=x64 ;;
arm64) arch=arm64 ;;
*) echo "pi has no release for $goarch" >&2; exit 1 ;;
esac
case "$goos" in
windows) name=pi-windows-$arch.zip ;;
darwin | linux) name=pi-$goos-$arch.tar.gz ;;
*) echo "pi has no release for $goos" >&2; exit 1 ;;
esac

# From the release's SHA256SUMS.
case "$name" in
pi-darwin-arm64.tar.gz) sum=d5e34f47eea56ec0aad6ef1a3bebb7256dc33392cae5b642f51a35a8443604c4 ;;
pi-darwin-x64.tar.gz) sum=54f3bfabcac202c0787aa80e5948798e4d35afeed8e492dab8e11e1cad21eccb ;;
pi-linux-x64.tar.gz) sum=acb943e33e71fe6f4db786f869724d3f43fa20dccac5d6b6b7e0d7461831a2f0 ;;
pi-linux-arm64.tar.gz) sum=028f26cc2d025091b994193660d5dc08ad50a71b4ec14928661ae3c9ab6e2f9e ;;
pi-windows-x64.zip) sum=0281e77aa0f6f0c7d7dbdc06dd1506595641fc33668bade8ab5e319d686ed879 ;;
pi-windows-arm64.zip) sum=d7360bf2c005df7c263385b7de5673f3cdc0cf3ec82aa4f19715f3ab8631f44c ;;
esac

dir=$(cd "$(dirname "$0")/../internal/agentbundle/bin" && pwd)/$goos-$goarch
mkdir -p "$dir"
dest="$dir/agent-${name#pi-}"
part=$(mktemp "$dest.XXXXXX")
trap 'rm -f "$part"' EXIT
curl -fsSL --retry 3 -o "$part" "https://github.com/earendil-works/pi/releases/download/v$AGENT_VERSION/$name"
if command -v sha256sum >/dev/null; then
    echo "$sum  $part" | sha256sum -c - >/dev/null
else
    echo "$sum  $part" | shasum -a 256 -c - >/dev/null
fi
mv "$part" "$dest"
echo "$dest"
