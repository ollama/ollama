# Interactive `ollama run`

## Tests

Keep regression tests for chat behavior in Go so they run in CI. For changes
that affect what users see or type, also run the terminal suite locally before
pushing. Run these commands from the repository root with Python 3 and tmux
installed.

```sh
go test -mod=readonly -count=1 ./agent/... ./cmd ./cmd/tui/...
out=$(mktemp -d)
echo "$out/screens"
go build -mod=readonly -buildvcs=false -o "$out/ollama" .
python3 -I -B cmd/tui/chat/testdata/streaming "$out/ollama" "$out/screens"
```

The suite uses a temporary home and a loopback model server. It needs no
downloaded models or sign-in. Inspect the relevant `.ansi` captures in
`$out/screens` for clipping, duplicate output and lost drafts.

For bugs that depend on terminal rendering or timing, add a checkpoint to
`testdata/streaming`. Pause the mock response until the expected screen is
visible so the test can catch failures during generation.

## How it draws

After every event, `chatModel.Update` asks the screen if it's `ready`, and `draw`
makes one frame:

1. `frame` moves finished text into blocks and returns the live rows, which are
   what can still change: the end of the answer, the prompt and the footer.
2. `transcript.take` returns the steps that come first, such as rows to print
   above the live ones.
3. `screen.draw` turns both into one write, with only the rows that changed.

| File | What it knows |
| --- | --- |
| `frames.go` | When to write. All the locking is here. |
| `screen.go` | What to write, and the quirks of terminals. |
| `position.go` | Which printed rows are still on screen. |
| `markdown.go` | The blocks and rows of an answer, and where in its source each ends. |
| `answer.go` | Which blocks of a streaming answer are finished, so they can be printed. |
| `answer_part.go` | Which rows of an unfinished block can be printed already. |
| `scroll.go` | Printed blocks, and drawing them again after a toggle or a resize. |
| `input_keys*.go` | Keys, pastes and the terminal's answers, per system. |

### The rules for an answer that's still being written

1. A printed row is final. No text that could still come may change it, the space
   above it, or the kind of block it's in. If any could, the row stays live.
2. "Printed up to here" is one place in the source, and it's the same place however
   the next line turns out. Empty lines belong to what follows them.
3. Everything the answer shows is there once: printed or live, never both and never
   neither.
4. A finished answer is the same, row for row, as one that was laid out at once.
5. While it's written, an answer looks the way it would if this were all of it.
   `closeMarks` tidies the end first, so half a mark or half a table doesn't show.

Nobody can see whether a row is printed or live. So when it isn't clear yet if a row
is final, wait.

### The rules for a window that changes size

1. The terminal wraps everything on screen again before the program hears of it. Only
   it knows where the cursor is then, so nothing above the live rows is touched until
   it has answered. A theme or a toggle doesn't change that.
2. Live rows that don't fit the window anymore are pushed into the scrollback. They
   count as printed the way they are there, and the rest is drawn again.
3. Between frames the cursor rests on the first live row, because that place stays
   right in most terminals. In kitty and VS Code it rests on the last one. Find out
   what a terminal does by trying it, not from what another one does.

Two things can't be right, so they aren't tried: live rows pushed off by a terminal
that tells of a new size late, as tmux and iTerm2 can, and a table that's taller than
the window while it's written.

### Keep these true too

- Only `screen` writes to the terminal.
- A printed row that may have scrolled away is never touched. It would be there
  twice.
- Never look for a place in what was drawn. Rows know their place in the source.
- An update costs the same however long the answer is.
- Little stays live. Tables and lines of code can't be printed before they end.
- A key only answers a question that has been on screen for a moment.

### Tests that look for trouble

`terminal_test.go` stands in for a terminal, with the quirks of real ones, and
`window_test.go` runs the program in it. After a change to how answers are laid out or
printed, run the first two for longer than CI does. They take a minute or two each:

```sh
go test -count=1 -run TestEveryCut ./cmd/tui/chat -more 2
go test -count=1 -run TestSizeChangesAtRandom ./cmd/tui/chat -sessions 20000
```

- `TestEveryCut` writes every short answer there is, letter by letter, and checks the
  rules at every letter.
- `TestSizeChangesAtRandom` does everything at once: long answers, new sizes, replies,
  tools, toggles, themes, the reader and a slow terminal. It's different every time, so
  one pass says little. When it fails, it prints the few steps that are enough. Add
  them to `TestSizeChanges`.
- `TestAnswersThatWentWrong` and `TestSizeChanges` have one case for each bug there was.
  A special case in the code needs one that fails without it.
