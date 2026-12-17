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
  chats open and carry on.

## The page

React and Tailwind 4. The look's tokens are in
`src/index.css`; shared pieces in `src/ui.tsx`; one file for each part of the
window. `src/store.ts` holds the state and every action. `src/types.ts`
mirrors the Go types by hand.

`npm run dev` in `ui/app` runs the page in any browser, with
`src/dev/fake.ts` playing Go: `/` is a new chat, `/?chat` a chat with tool
calls and an approval, `/?onboarding`, `/?page=settings`, `/?page=apps`.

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
