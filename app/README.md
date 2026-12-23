# Ollama for macOS and Windows

## Download

- [macOS](https://ollama.com/download/Ollama.dmg)
- [Windows](https://ollama.com/download/OllamaSetup.exe)

## Development

### Desktop App

```bash
go generate ./... &&
go run ./cmd/app
```

### Linux (preview)

Install the Ollama CLI (the app supervises `ollama serve` unless a service is
already configured) and the GTK/WebKitGTK development packages. Note that the
install script can replace an existing Ollama service, so configure the app for
an existing endpoint instead if you do not want that:

```bash
curl -fsSL https://ollama.com/install.sh | sh
sudo apt install libgtk-3-dev libwebkit2gtk-4.1-dev
```

Build the UI and launch the app:

```bash
(cd app/ui/app && npm ci && npm run build)
go build -o ollama-app ./app/cmd/linux
./ollama-app
```

Set `OLLAMA_HOST` before launching to use an existing server instead of
starting one. When no Ollama service is running, the app starts and supervises
its own `ollama serve` process. Use the tray's "Install as a user service" item to run
it as a systemd user service instead.

On startup, the app adopts the model path and server settings from an existing
user or system service, so the Settings page matches the running server.

Use `--browser` to open the same UI in the default browser instead of a native
window. Closing the window keeps the app running in the tray; use the tray's
Quit item to exit.

Install the app at login and start it hidden in the tray:

```bash
./ollama-app --install-autostart
./ollama-app --hidden
```

Remove the autostart entry with `./ollama-app --remove-autostart`.

When you run the app from a build directory, install the launcher entry and
icon for your user so the desktop can resolve the window and taskbar icon:

```bash
./ollama-app --install-desktop
```

Remove them with `./ollama-app --remove-desktop`. The Debian package installs
the same files system-wide, so this step is only needed for local builds.

#### Packaging

`scripts/build_linux_app.sh` builds the binary with the app version injected and
produces a Debian package plus a portable tarball:

```bash
./scripts/build_linux_app.sh
# dist/ollama-app_<version>_<arch>.deb
# dist/ollama-app-linux-<arch>.tar.gz
```

Set `SKIP_UI=1` to reuse an existing `app/ui/app/dist` build. The release
workflow runs the same script on Ubuntu and uploads the artifacts.

Cross-compiling for another architecture needs more than `GOARCH`: the script
builds with cgo and links GTK/WebKitGTK, so the target libraries and
`pkg-config` must be available. Build natively on the target architecture, or
configure the cross toolchain (for example `CC=aarch64-linux-gnu-gcc`,
`PKG_CONFIG_PATH` and a sysroot) before running the script with
`GOARCH=arm64`.

### UI Development

#### Setup

Install required tools:

```bash
go install github.com/tkrajina/typescriptify-golang-structs/tscriptify@latest
```

#### Develop UI (Development Mode)

1. Start the React development server (with hot-reload):

```bash
cd ui/app
npm install
npm run dev
```

2. In a separate terminal, run the Ollama app with the `-dev` flag:

```bash
go generate ./... &&
OLLAMA_DEBUG=1 go run ./cmd/app -dev
```

The `-dev` flag enables:

- Loading the UI from the Vite dev server at http://localhost:5173
- Fixed UI server port at http://127.0.0.1:3001 for API requests
- CORS headers for cross-origin requests
- Hot-reload support for UI development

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
