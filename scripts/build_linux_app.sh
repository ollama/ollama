#!/bin/sh
set -eu
umask 022

SRC_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$SRC_DIR"

VERSION=${VERSION:-$(git describe --tags --first-parent --abbrev=7 --long --dirty --always 2>/dev/null | sed -e 's/^v//g')}
VERSION=${VERSION:-0.0.0}
GOARCH=${GOARCH:-$(go env GOARCH)}
DIST_DIR=${DIST_DIR:-"$SRC_DIR/dist"}
STAGE_DIR="$DIST_DIR/linux-app-$GOARCH"

case "$GOARCH" in
amd64) DEB_ARCH=amd64 ;;
arm64) DEB_ARCH=arm64 ;;
*)
	echo "unsupported GOARCH: $GOARCH" >&2
	exit 1
	;;
esac

if [ "${SKIP_UI:-0}" != "1" ]; then
	(cd app/ui/app && npm ci && npm run build)
fi
if [ ! -f app/ui/app/dist/index.html ]; then
	echo "missing app/ui/app/dist; run npm ci && npm run build in app/ui/app" >&2
	exit 1
fi

rm -rf "$STAGE_DIR"
mkdir -p \
	"$STAGE_DIR/DEBIAN" \
	"$STAGE_DIR/usr/bin" \
	"$STAGE_DIR/usr/share/applications" \
	"$STAGE_DIR/usr/share/doc/ollama-app" \
	"$STAGE_DIR/usr/share/icons/hicolor/256x256/apps"

# The release workflow injects the CLI version through GOFLAGS. The app needs
# its own version, so build it directly with both values.
unset GOFLAGS || true
CGO_ENABLED=1 GOARCH="$GOARCH" go build -trimpath \
	-ldflags "-s -w -X=github.com/ollama/ollama/app/version.Version=$VERSION -X=github.com/ollama/ollama/version.Version=$VERSION" \
	-o "$STAGE_DIR/usr/bin/ollama-app" ./app/cmd/app

cat >"$STAGE_DIR/usr/share/applications/ollama-app.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Ollama
Comment=Ollama desktop app
Exec=ollama-app %u
MimeType=x-scheme-handler/ollama;
Icon=ollama
Terminal=false
Categories=Utility;Development;
StartupWMClass=Ollama-app
StartupNotify=true
EOF

python3 - "$SRC_DIR/app/assets/app.ico" "$STAGE_DIR/usr/share/icons/hicolor/256x256/apps/ollama.png" <<'PY'
import struct
import sys

src, dst = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()
if data[:4] != b"\x00\x00\x01\x00":
    raise SystemExit("not an ico file")
count = struct.unpack("<H", data[4:6])[0]
for i in range(count):
    off = 6 + i * 16
    size = struct.unpack("<I", data[off + 8:off + 12])[0]
    img = struct.unpack("<I", data[off + 12:off + 16])[0]
    entry = data[img:img + size]
    if entry[:8] == b"\x89PNG\r\n\x1a\n":
        open(dst, "wb").write(entry)
        break
else:
    raise SystemExit("no png icon in ico")
PY

# The notices Settings opens: the page's, then the Go packages'.
LICENSE_DIR="$DIST_DIR/linux-app-licenses-$GOARCH"
cmake -DGO_EXECUTABLE="$(command -v go)" -DSOURCE_DIR="$SRC_DIR" -DBINARY_DIR="$SRC_DIR/build/go-license" \
	-DOUTPUT_DIR="$LICENSE_DIR" -DTARGETS="linux/$GOARCH" -DAPP_ONLY=ON \
	-P cmake/generate_go_license.cmake
{
	printf 'Ollama third-party notices\n\nDesktop UI\n==========\n\n'
	cat app/ui/app/.vite/APP_LICENSE
	printf '\n'
	cat "$LICENSE_DIR/GO_LICENSE"
} >"$STAGE_DIR/usr/share/doc/ollama-app/LICENSES.txt"
rm -rf "$LICENSE_DIR"

PKG_VERSION=$(printf '%s' "$VERSION" | sed -e 's/[^A-Za-z0-9.+~]/./g')
cat >"$STAGE_DIR/DEBIAN/control" <<EOF
Package: ollama-app
Version: $PKG_VERSION
Architecture: $DEB_ARCH
Maintainer: Ollama <hello@ollama.com>
Section: utils
Priority: optional
Depends: libc6, libgtk-3-0 | libgtk-3-0t64, libwebkit2gtk-4.1-0
Recommends: ollama
Description: Ollama desktop app (Linux preview)
 Ollama desktop UI with a tray icon and service management.
EOF

mkdir -p "$DIST_DIR"
dpkg-deb --build --root-owner-group "$STAGE_DIR" "$DIST_DIR/ollama-app_${PKG_VERSION}_${DEB_ARCH}.deb"
tar -C "$STAGE_DIR" --exclude=DEBIAN -czf "$DIST_DIR/ollama-app-linux-${GOARCH}.tar.gz" .
rm -rf "$STAGE_DIR"

echo "Built:"
echo "  $DIST_DIR/ollama-app_${PKG_VERSION}_${DEB_ARCH}.deb"
echo "  $DIST_DIR/ollama-app-linux-${GOARCH}.tar.gz"
