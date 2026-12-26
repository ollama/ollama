# Ollama for macOS and Windows

## Download

- [macOS](https://ollama.com/download/Ollama.dmg)
- [Windows](https://ollama.com/download/OllamaSetup.exe)

## Development

The app is Go, a native window (WKWebView on macOS, WebView2 on Windows)
and a React page in `ui/app`. [AGENTS.md](AGENTS.md) explains how they fit
together and how to work on each.

### Desktop App

```bash
npm --prefix ui/app install &&
npm --prefix ui/app run build &&
go run ./cmd/app
```

### The page

To work on the page in any browser, with `src/dev/fake.ts` playing Go:

```bash
cd ui/app
npm install
npm run dev
```

To run it in the app with hot reload, start `npm run dev`, then in another
terminal:

```bash
OLLAMA_DEBUG=1 go run ./cmd/app -dev
```

`-dev` loads the page from Vite at http://localhost:5173 and keeps the
app's database apart when `OLLAMA_APP_DB_PATH` is set. `OLLAMA_DEBUG=1`
lets Safari's Web Inspector attach to the window.

## Build


### Windows

- https://jrsoftware.org/isinfo.php


**Dependencies** - either build a local copy of ollama, or use a github release
```powershell
# Local dependencies
.\scripts\deps_local.ps1

# Release dependencies
.\scripts\deps_release.ps1 0.6.8
```

**Build**
```powershell
.\scripts\build_windows.ps1
```

### macOS

CI builds with Xcode 14.1 for OS compatibility prior to v13.  If you want to manually build v11+ support, you can download the older Xcode [here](https://developer.apple.com/services-account/download?path=/Developer_Tools/Xcode_14.1/Xcode_14.1.xip), extract, then `mv ./Xcode.app /Applications/Xcode_14.1.0.app` then activate with:

```
export CGO_CFLAGS="-O3 -mmacosx-version-min=12.0"
export CGO_CXXFLAGS="-O3 -mmacosx-version-min=12.0"
export CGO_LDFLAGS="-mmacosx-version-min=12.0"
export SDKROOT=/Applications/Xcode_14.1.0.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
export DEVELOPER_DIR=/Applications/Xcode_14.1.0.app/Contents/Developer
```

**Dependencies** - either build a local copy of Ollama, or use a GitHub release:
```sh
# Local dependencies
./scripts/deps_local.sh

# Release dependencies
./scripts/deps_release.sh 0.6.8
```

**Build**
```sh
./scripts/build_darwin.sh
```
