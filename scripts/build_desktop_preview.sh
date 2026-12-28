#!/bin/sh
# Build only the desktop client and reuse the installed Ollama runtime.
set -eu
cd "$(dirname "$0")/.."

[ "$(uname -s)" = Darwin ] || { echo "This preview requires macOS." >&2; exit 1; }
installed=${OLLAMA_RUNTIME_APP:-/Applications/Ollama.app}/Contents
output=${1:-dist/preview}/Ollama.app
for item in Resources/ollama Resources/llama-server Frameworks/Squirrel.framework/Versions/A/Squirrel; do
    if [ ! -x "$installed/$item" ]; then
        echo "Missing runtime component at $installed/$item" >&2
        exit 1
    fi
done
if [ -e "$output" ] || [ -L "$output" ]; then
    echo "$output already exists. Supply a fresh output directory as the first argument." >&2
    exit 1
fi

export GOMAXPROCS=1 RAYON_NUM_THREADS=1 UV_THREADPOOL_SIZE=1
(cd app/ui/app && bun run build)

version=$(git describe --tags --first-parent --abbrev=8 --long --always | sed 's/^v//')
bundle="$output/Contents"
framework="$bundle/Frameworks/Squirrel.framework"
mkdir -p "$(dirname "$output")"
mkdir "$output"
cp -RP app/darwin/Ollama.app/Contents "$bundle"
mkdir -p "$bundle/MacOS" "$bundle/Frameworks"
go build -p 1 -tags libsqlite3 -mod=readonly \
    -ldflags="-s -w -X github.com/ollama/ollama/app/version.Version=$version-preview -X main.channel=preview" \
    -o "$bundle/MacOS/Ollama" ./app/cmd/app

cp -cRP "$installed/Resources/." "$bundle/Resources/"
cp -cRP "$installed/Frameworks/Squirrel.framework" "$framework"
cp "$bundle/MacOS/Ollama" "$framework/Versions/A/Squirrel"
cp app/cmd/squirrel/Info.plist "$framework/Versions/A/Resources/Info.plist"
plutil -replace CFBundleIdentifier -string com.electron.ollama.preview "$bundle/Info.plist"
plutil -replace CFBundleDisplayName -string "Ollama Preview" "$bundle/Info.plist"
plutil -replace CFBundleName -string "Ollama Preview" "$bundle/Info.plist"
plutil -replace LSUIElement -bool NO "$bundle/Info.plist"
plutil -remove CFBundleURLTypes "$bundle/Info.plist"
plutil -replace CFBundleShortVersionString -string "$version-preview" "$bundle/Info.plist"
plutil -replace CFBundleVersion -string "${version%%-*}" "$bundle/Info.plist"
codesign --force --sign - --timestamp=none "$framework"
codesign --force --sign - --timestamp=none "$output"
codesign --verify --deep --strict "$output"
"$bundle/MacOS/Ollama" --version
echo "$output"
