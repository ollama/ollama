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

### macOS preview

Build the current Mac architecture with the runtime from an installed copy of
Ollama. From the repository root, with Go, Xcode command line tools and Bun
available, run

```sh
(cd app/ui/app && bun install --no-save)
sh scripts/build_desktop_preview.sh
```

Open `dist/preview/Ollama.app` in Finder. The build refuses to replace an
existing app. Pass another output directory for subsequent builds. Set
`OLLAMA_RUNTIME_APP` if Ollama is installed outside `/Applications`.

The preview uses a separate bundle identifier, skips updates and leaves the
installed CLI and login item alone. It uses a running Ollama server when one
is available. A separately started `ollama serve` keeps running after the
preview closes. The default local chat database and settings are shared.
For an isolated chat database, launch the executable with
`OLLAMA_APP_DB_PATH` set to a different file.

### Code and skills

In Code mode, select a project folder for this session. The model receives
a filtered list of top-level names. Models with tools can request subfolders
and UTF-8 files up to 64 KiB. Writes require “Ask before writing” and a
separate confirmation for each proposed file. Chat history can include tool
results. Cloud models ask for permission before receiving project context or
skill instructions. Type `/` or use Skills to select a skill from the current
user's `~/.agents/skills` or Ollama skill directories.

Closing the window revokes folder access and declines any outstanding
write requests. Changing folders also revokes the previous selection.
A saved conversation can still contain text the model read earlier.

### Finding conversations

Click the title of an open chat to rename it, choose a category or set its
status. The chat’s **…** menu also offers quick renaming and **Category &
status**. Use the folder button above the list to create and manage categories.
Removing a category keeps the chats, favorites and statuses.

Open **Recent** to group conversations by category or status, or sort titles
alphabetically. The filter button combines category, status and favorites.
Press ⌘K on macOS or Ctrl+K on Windows to search titles, first messages,
categories and statuses across all chats. **Search all messages** also
finds matches inside older messages. Select a match to jump to it.

Long chats render a page at a time. Use **Show earlier messages** and
**Show later messages** to read around a search result, or jump straight
to the latest reply. Paging does not change what the model can use.
Reading positions and text drafts stay in memory during the session.

Drag the right edge of the sidebar to resize it. Double-click to reset. With
the separator focused, use the arrow keys to resize or Enter to reset. The
desktop profile remembers the width and grouping. Filters clear on relaunch.

### Cloud usage

Open the account menu to check the plan allowance and remaining purchased
credits. With Cloud enabled, **Cloud usage** shows activity for the last
24 hours, 7 days or 30 days. Expand **Usage by model** to check request
counts and usage value. The desktop app reads these reports on demand
from the signed-in Ollama server. Checking usage does not run a model.

The [balance report](https://docs.ollama.com/api/balance) follows the plan
cycle. The [activity report](https://docs.ollama.com/api/cloud-usage)
combines usage covered by the plan and purchased credits. The app estimates
purchased usage only when the entire selected range falls within a period
with zero included allowance. Older plans may report session and weekly
limits and request counts only.

### Context and reasoning

Click the percentage beside the model picker in Chat or Code. For a local
model, drag the context slider or click a size. The next message uses that
window on every tool pass. Larger windows can use more memory. Changing a
preference does not load the model or restart the Ollama service.

For Cloud, the slider sets an estimated history budget. The app keeps the
current turn and its tool results together and leaves out older exchanges
as needed. Reset restores the full history. The model's server window and
the local chat record are unchanged.

Use **Reasoning** in the panel or the lightbulb in the composer. Available
choices come from the model. The desktop app saves both settings locally per
model and tag. **Reset** next to either setting restores just that default.

### Models

Open **Models** from the sidebar or the model picker. **Discover** searches
the [Ollama catalogue](https://ollama.com/search). Open a model to inspect
its variants, sizes and input types. A local variant downloads through the
running Ollama service. A cloud variant opens the chat model selector without
downloading local weights. Downloads run one at a time and continue while you
navigate the app. You can pause a pull and resume it using Ollama's cached
layers.

**Installed** reads the local inventory, including models that cannot chat.
Choose a model to start a chat or open a compatible Studio tool. Unload a
running model to release memory while keeping it on disk. Updating or
removing a local model asks for confirmation and checks the selected digest.

### Studio

**Studio** works with locally installed models. Each tool keeps its own
inputs while you switch between tools. Leaving Studio clears them. The
model runs only when you submit. Studio results stay out of chat history.

| Tool | What you can do |
| --- | --- |
| Images | Describe PNG, JPEG or WebP images, read text or ask about a chart. |
| Transcribe | Transcribe speech or translate it into the selected language. |
| Speech | Generate speech from text, preview it and save a WAV. With an installed speech model, this action is also available on chat replies. |
| Compare | Generate embeddings, copy the vectors as JSON or compare two inputs by cosine similarity. |
| Decide | Classify an input with a yes/no question or a list of choices and inspect the scores. |

Media files are limited to 10 MB each. Select up to 32 MB at a time
in the native attachment picker. Audio accepts WAV and can import
MP3 and M4A voice memos up to five minutes long when the platform supports
the codec. The app converts compressed recordings to mono 16 kHz WAV in
memory and leaves the original file alone. **Find models** opens a matching
catalogue search when a tool has no compatible local model.

### Measuring desktop overhead

From the repository root, benchmark the store with a 150-message chat
and three attachments. This benchmark uses a temporary database and
does not run a model.

```sh
go test ./app/store -run '^$' -bench '^BenchmarkChatHistory$' -benchmem
```

On macOS, include the app's WebKit content, networking and GPU processes
when measuring the window. Measure the Ollama server and runners separately.
Compare an idle window, a sequence of chat switches and the return to idle
with the same chat database and no generation in progress.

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
bun install --no-save
bun run dev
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
