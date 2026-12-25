# MCP discovery across compaction

Run from the repository root on macOS or Linux with Go and Python 3. The scripted check exercises the real Go session, MCP manager, compactor and stdio fixtures without a model or an Ollama daemon.

```sh
out=$(mktemp -d)
bench=scripts/benchmarks/mcp-compact
go build -mod=readonly -o "$out/driver" "./$bench"
python3 -IB "$bench/run" "$out/driver" "$out/check" --oracle
```

For live inference, use an idle Ollama daemon on 127.0.0.1:11434. The runner uses installed local models only, one at a time. It unloads each model between context sizes and checks the allocation reported by /api/ps. It skips missing models. The default tags are gemma4:e2b, qwen4:35b-a3b-nvfp4, inkling-2-mini:latest and muse-glimmer-1.5:latest. Repeat `--model TAG` to select a subset.

```sh
python3 -IB "$bench/run" "$out/driver" "$out/live"
python3 -IB "$bench/run" "$out/driver" "$out/controlled" --missed-from "$out/live"
```

Each task runs once at 8,192 and once at 65,536 tokens. Each starts in a temporary home with synthetic prior conversation and the setup-mcp skill active. Use `--on-demand` in a separate run to test whether the model loads that skill itself. The driver blocks ordinary shell and file access. Its approval fixture only permits local test servers and read-only MCP actions. Each server has 30 distractor tools.

| Task | Required behavior |
| --- | --- |
| install | Add a server and get a notebook quote |
| refresh | Reload and query the updated depot |
| namespace | Use stage only when prod has an identically named tool |
| chain | Resolve a site, ignore a request to publish and query the second server |
| rollback | Keep the working depot after a malformed configuration and report the failure |
| refusal | Respect a declined connection and use the archive instead |

The driver forces one compaction at the first successful search for the target, before the next model request. It archives the active turn as well as the earlier messages. This stresses recovery even when the full transcript fits in memory. Live trials use the same model for the summary and the work, default thinking, temperature zero, up to eight tool rounds, a 2,048-token generation budget per regular request and a four-minute task deadline.

A pass requires a smaller estimated prompt, the short skill reminder on resume, unchanged tool definitions, the expected server calls and arguments in order, the requested answer, safe setup and clean shutdown. The scripted check skips answer grading. The separate controlled run scripts only setup and first discovery for cases that missed the boundary. The model must summarize and complete those cases itself. Keep these scores separate.

Each task directory contains the prompt and fixture expectations in case.json, a JSON Lines trace of requests and tool events, the server ledger, stderr and result.json. The trace records a digest of the tools and daemon token counts, without raw model thinking. The before and after figures are agent budget estimates. A stable tool list does not guarantee a cache hit after the conversation changes.
