# Interactive `ollama run` tests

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
