# The Ollama app

A native window (`cmd/app`) shows a React page (`ui/app`). There's no server
or port: the page is built into the binary and passes messages to Go (`ui`).

- **Page to Go:** `call(op, args)` in `bridge.ts`, answered by `Handle` in
  `ui/ui.go`.
- **Go to page:** events (`ui/events.go`), heard with `on()`.
- **Chats** run on Ollama's agent, in `../agent` (`ui/turns.go`), and are kept
  in the app's SQLite database (`store`).

To add something the page does: an operation in `Handle`, its type in
`types.ts`, an action in `store.ts`, and a case in `dev/fake.ts`.

## Running it

[README.md](README.md) has the commands. In `ui/app`, `npm run dev` runs the
page in a browser, with `dev/fake.ts` in place of Go.

`go run ./app/cmd/app` uses the installed app's database, and stops its server.
To leave those alone, run it with an empty `HOME` and no `ollama` on `PATH`.

With `OLLAMA_DEBUG=1`, the app's log has every operation and the page's errors. It's
`~/.ollama/logs/app.log`, or `%LOCALAPPDATA%\Ollama\app.log` on Windows.

## Checks

```bash
npm --prefix app/ui/app test
npm --prefix app/ui/app run build   # the Go code embeds it
go test ./app/... ./agent/...
GOOS=windows CGO_ENABLED=0 go vet ./app/cmd/app ./app/ui
```
