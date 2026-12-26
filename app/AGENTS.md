# The Ollama app

Go (`cmd/app`, `ui`), a native window, and a React page (`ui/app`). There's
no server or port: the window serves the page from the binary and passes
messages.

- **Page → Go:** `call(op, args)` in `ui/app/src/bridge.ts` resolves with Go's
  answer. On macOS it posts to a `WKScriptMessageHandlerWithReply`
  (`cmd/app/window_darwin.m`); on Windows to WebView2 (`window_windows.go`).
  Every operation is in `Handle` in `ui/ui.go`.
- **Go → page:** numbered events (`ui/events.go`), heard with `on()`. A chat's
  snapshot (`chat.open`) carries the seq it's current to.
- **Chats** run on Ollama's agent, `../agent`: each message is one
  `agent.Session` run with the conversation so far (`ui/turns.go`), whose
  events `ui/chats.go` turns into blocks. Tool calls that ask wait on the
  page for the person; in Auto, the agent's reviewer grades them first.
  Chats are kept in the app's SQLite tables (`ui/history.go`), so older
  chats open and carry on. After the first reply the model names each one
  (`ui/names.go`).
- **A message sent while a chat works** doesn't stop it: the agent takes it
  between its steps (`Session.Interject`), and until then it can be taken
  back.
- **Asking.** In Ask, reading in the chat's folder and commands that only
  look there (`looksOnly` in `ui/commands.go`) run without asking; the rest
  asks. Always allowing an edit covers every file in the folder but Git's
  and secrets (`editScope` in `ui/changes.go`).
- **Commands** run as long as they need: after two minutes, or when the
  person asks, one goes on in the background and the reply carries on; the
  model hears when it ends (`ui/commands.go`). Quitting stops them.
- **Changes.** Before the agent edits or writes a file, the chat keeps a copy
  (`ui/changes.go`), for what a reply changed, Undo, and putting files back
  when an older message is edited. Files only commands change aren't kept.
  In a Git repository the panel shows what changed since the last commit,
  whatever changed it (`ui/git.go`).
- **Worktrees.** A new chat in a Git repository can work in a worktree of its
  own, made with its first message in `~/.ollama/worktrees`, on a branch named
  `ollama/…` (`ui/worktree.go`). Once no chat has one it goes at the next start,
  unless something in it isn't committed.
- **Notifications** (`Host.Notify`) say a chat finished or needs the person
  while the window isn't in front. On a Mac they need the app's bundle, so
  `go run` shows none.

## The page

React and Tailwind 4. The look's tokens are in
`src/index.css`; shared pieces in `src/ui.tsx`; one file for each part of the
window. `src/store.ts` holds the state and every action. `src/types.ts`
mirrors the Go types by hand.

`npm run dev` in `ui/app` runs the page in any browser, with
`src/dev/fake.ts` playing Go: `/` is a new chat, `/?chat` one with tool calls
and an approval, `/?open=cart` one that changed files, `/?onboarding`,
`/?page=settings`, `/?page=apps`.

The page fills the window, and what's beside it lies over it: the sidebar, a column
(`src/Sidebar.tsx`), and where a chat works and what it changed, in bubbles
(`float` in `src/index.css`, `src/Side.tsx`). `Room` in `src/App.tsx` measures
what they take and keeps the chat clear of them.

Motion is in `src/motion.ts`: it shows where things go, and skips itself with
Reduce Motion on or the window hidden. Hotkeys run in `useWindowKeys` in
`src/App.tsx`, and `src/Keys.tsx` lists them for the person (⌘/): keep the two
in step.

A popup is placed once, as it opens (`usePlace` in `src/ui.tsx`), so it never
moves. The top of the window drags it: what's laid over it must let the
pointer through, but for its buttons.

To add something the page does: the operation in `Handle`, its type in
`types.ts`, an action in `store.ts`, and a case in `fake.ts`.

## Checks

```bash
go test ./app/... ./agent/...
npm --prefix app/ui/app test
npm --prefix app/ui/app run build   # app/ui embeds its dist
GOOS=windows CGO_ENABLED=0 go vet ./app/cmd/app/ ./app/ui/
```

## Running the app

Build the page, then `go run ./app/cmd/app`; `-dev` loads the page from
`npm run dev`. With `OLLAMA_DEBUG=1`, `~/.ollama/logs/app.log` shows each
operation the page runs and the page's errors, and Safari's Develop menu can
inspect the window.

Careful: at startup the app stops the server in the installed app's PID
file, and outside `-dev` every process named `ollama` if its own server
can't take the port. It also uses the installed app's database. To try it
alongside an installed Ollama, run it with an empty `HOME` and `ollama` off
its `PATH`.
