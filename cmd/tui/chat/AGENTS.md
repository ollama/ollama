# Interactive `ollama run`

## How it draws

Text that's final is printed once, and then it belongs to the terminal. What's under it is
live and drawn again whenever it changes: the end of the answer, the prompt and the line
below. Only `screen.go` writes to the terminal, and `frames.go` decides when.

Keep these true:

- **Printed is final.** If more text could still change a row, keep it live. If a row may have
  scrolled away, leave it alone, or it's there twice.
- **Rows know their place in the source.** Go by that, never by what was drawn.
- **After a new window size, ask.** Only the terminal knows where everything is then.
- **Updates stay cheap**, however long the answer is.

Terminals differ. Find out what one does by trying it. What we know is in `screen.go`.

## How it looks

Plain text at the left edge, at most 90 columns wide or what `/set width` says. One gray, and
color only where it means something. A step takes one line, and Ctrl+O has the rest. The prompt
doesn't jump up while Ollama works.

## Tests

Write short Go tests that do what a person would do. The whole package takes a few seconds and
should stay that way. `window_test.go` runs the chat in a pretend terminal.

If a change affects what people see or type, also play the short session in a real one. It
needs Python 3 and tmux:

```sh
go build -mod=readonly -buildvcs=false -o /tmp/ollama .
python3 -I -B cmd/tui/chat/testdata/streaming /tmp/ollama /tmp/screens
```
