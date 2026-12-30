# Ollama for macOS and Windows

## Download

- [macOS](https://ollama.com/download/Ollama.dmg)
- [Windows](https://ollama.com/download/OllamaSetup.exe)

## Development

### Run the desktop app

From the repository root, install the frontend dependencies and build the UI that Go embeds in the app.

```bash
cd app
npm ci --prefix ui/app
go generate ./ui
go run ./cmd/app
```

Run `go generate ./ui` again after changing the frontend to update the embedded build.

### Develop with hot reload

After the initial build, start Vite from the `app` directory.

```bash
npm --prefix ui/app run dev
```

In a second terminal, also in `app`, run the desktop app.

```bash
OLLAMA_DEBUG=1 go run ./cmd/app -dev
```

The app loads the UI from http://localhost:5173. Use the desktop window to test features that call Go through the native message handler.

## Build

### Third-party notices

**Settings → Open source licenses** opens `THIRD_PARTY_NOTICES.txt` from
`Contents/Resources` on macOS or `lib\ollama` on Windows. Desktop packaging
combines the existing Go and native notices with the bundled UI licenses
collected by Vite.

If a package omits its license text or embeds separately licensed assets,
include the upstream notice in `ui/app/licenses/` and reference it from
`ui/app/licenses/index.js`.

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
