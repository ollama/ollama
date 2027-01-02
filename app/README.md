# Ollama for macOS, Windows and Linux

## Download

- [macOS](https://ollama.com/download/Ollama.dmg)
- [Windows](https://ollama.com/download/OllamaSetup.exe)

## Development

Building the UI requires Node.js 22.12 or later and npm. To match CI, use
Node.js 26 LTS (`nvm use` in the `app` directory).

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

### Linux (preview)

Install the Ollama CLI and the GTK and WebKitGTK development packages (WebKitGTK 2.40 or later).

```bash
sudo apt install libgtk-3-dev libwebkit2gtk-4.1-dev
```

Build and run the app as above. `go generate ./ui` then `go run ./cmd/app`, from `app`.

The app uses the Ollama server that is already there:

| Server | Who runs `ollama serve` | Settings in the app |
| --- | --- | --- |
| none | the app | applied by restarting it |
| `systemd --user` service | systemd | written to a drop-in, then restarted |
| system-wide service | systemd | read-only |
| started by hand, or remote (`OLLAMA_HOST`) | not the app | read-only |

The tray icon starts, stops and restarts what the app manages, and can install Ollama as a user service. It needs a StatusNotifierItem host: KDE, XFCE and Cinnamon have one, and GNOME needs the AppIndicator extension. With a tray, closing the window keeps the app running. Without one, it quits.

When you run the app from a build directory, `ollama-app --install-desktop` adds its launcher entry, icon and `ollama://` handler for your user, and `--remove-desktop` removes them.

#### Packaging

`scripts/build_linux_app.sh` builds a Debian package and a tarball in `dist`. It also needs CMake. Set `SKIP_UI=1` to reuse a built UI. The app links GTK with cgo, so build natively for each architecture, or set up a cross toolchain and sysroot before setting `GOARCH`.

Updates come from the package manager.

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
