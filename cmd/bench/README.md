Ollama Benchmark Tool
---------------------

A Go-based command-line tool for benchmarking Ollama models with configurable parameters, warmup phases, TTFT tracking, VRAM monitoring, and benchstat/CSV output.

## Features

 * Benchmark multiple models in a single run
 * Support for both text and image prompts
 * Configurable generation parameters (temperature, max tokens, seed, etc.)
 * Bounded concurrent native and OpenAI-compatible chat requests
 * Warmup phase before timed epochs to stabilize measurements
 * Time-to-first-token (TTFT) tracking per epoch
 * Model metadata display (parameter size, quantization level, family)
 * VRAM and CPU memory usage tracking via running process info
 * Exact prompt token length for reproducible benchmarks
 * Benchstat and CSV output formats

## Building from Source

```
go build -o ollama-bench ./cmd/bench
./ollama-bench -model gemma3 -epochs 6 -format csv
```

Using Go Run (without building)

```
go run ./cmd/bench -model gemma3 -epochs 3
```

## Usage

### Basic Example

```
./ollama-bench -model gemma3 -epochs 6
```

### Benchmark Multiple Models

```
./ollama-bench -model gemma3,gemma3n -epochs 6 -max-tokens 100 -p "Write me a short story" | tee gemma.bench
benchstat -col /name gemma.bench
```

### With Image Prompt

```
./ollama-bench -model qwen3-vl -image photo.jpg -epochs 6 -max-tokens 100 -p "Describe this image"
```

### Controlled Prompt Length

```
./ollama-bench -model gemma3 -epochs 6 -prompt-tokens 512
```

`-prompt-tokens N` makes every warmup and timed request exactly N prompt tokens
as the server counts them, chat template included. Prompt sizes are reproducible
across models and can be placed on a chosen boundary, which matters when prefill
cost depends on how the prompt divides into kernel tiles.

Sizing runs once per model before the timed epochs and costs about 6 extra
requests, 10 at worst. It packs whole HumanEval problems up to the largest set
measuring at or under N, then covers the remaining few tokens with single-letter
pad units in the header comment, one token each. Padding is around 1% of the
prompt at typical sizes; the coding request is always whole, untruncated
problems.

Limits:

 * a target below the smallest single problem is an error -- use `-p` instead
 * a target above what the full problem set measures (~15-25k tokens, tokenizer
   dependent) is an error that names the largest size the model can take
 * a request whose prompt size differs from N warns, since a size that moves
   after sizing leaves the prefill numbers incomparable

### Thinking, Temperature And Runner Control

`-think` (or `-think=false`) sends an explicit thinking request on both
transports; when the flag is absent nothing is sent and each server applies
its own default (Ollama enables thinking on thinking-capable models). Over
`-openai` the request carries `chat_template_kwargs: {"enable_thinking": ...}`,
which template-based servers (vLLM, Splash, oMLX) honor. Ollama's own OpenAI
endpoint ignores that field and maps `reasoning_effort` instead, so for Ollama
use the native transport. The per-attempt REASONING_TOKENS/REASONING_SOURCE
columns are the evidence for whether the server actually obeyed.

`-temperature` is sent only when given on the command line; an unset flag lets
the model's recommended default apply, and an explicit value (including 0) is
always sent.

`-runner` pins the runner variant of a manifest-list tag on the native
transport, so a tag that gains a second variant cannot silently reroute a run.
Single-variant tags reject the preference with a 400; bench retries the request
once without the pin, warns on stderr, and drops the pin for the rest of that
model's run. `-runner` cannot be combined with `-openai`.

### Concurrent Chat

```sh
OLLAMA_HOST=127.0.0.1:11439 ./ollama-bench -model gemma3 \
  -concurrency 4 -epochs 32 -warmup 4 -retries 0 \
  -prompt-tokens 512 -max-tokens 512 -num-ctx 8192 \
  -format csv -output concurrent.csv 2> concurrent.stderr
```

Run against your intended server; the port above is an example, not a server
started by bench. Set `OLLAMA_NUM_PARALLEL` on that server before loading the
model. Increasing it can increase memory use.

`-concurrency` is the maximum number of in-flight requests. Workers start
together and each sends another request when its previous one finishes.
`-epochs` is the total logical request count per model, not a count per worker;
it must be a multiple of `-concurrency`: a last round that cannot fill every
worker runs at a lower batch size but still counts toward wall time, which
lowers the summary rates. `-warmup` remains a total request count and uses
the same concurrency limit. All warmups finish before timing starts. Use at least
one warmup per worker when measuring scaling. Models run sequentially.
Serial warmup failures print a warning and do not stop later warmups or measured
requests. Concurrent warmup failures cancel the remaining warmups and return an
error.

Prompt sizing happens before warmup. Each request gets a fresh nonce to reduce
prefix reuse; inspect cached-token counts rather than assuming zero cache hits.
`-retries` controls retries after a normally completed short response. Its default
is 3, preserving serial behavior. Set it to 0 for scaling comparisons, including
the concurrency-1 baseline. Aggregate counts include every successful physical
attempt when retries are enabled. Measured transport/stream failures cancel peers
and return a nonzero exit; they are never retried as short responses.

Keep these quantities separate:

 * client concurrency: in-flight HTTP requests, controlled by `-concurrency`
 * runner capacity: configured parallel slots, controlled on the server
 * execution batch width: independent sequence rows actually forwarded together

Concurrent requests may only queue. Verify execution batching with a separate
short runner trace, including a capacity-1/concurrency-2 queueing control, then
turn tracing off for performance runs. `num_batch` controls token-processing
limits, not the number of independent sequences. Hold runner capacity fixed
while comparing client concurrency 1, 2, 4, and 8.

Cold-load runs (`-k > 0`) require concurrency 1. Native warm chat keeps the model
resident and unloads only after all workers finish. Concurrent `-openai` runs
leave residency to the endpoint: they send no `keep_alive` extension and make no
Ollama-specific unload calls. Serial `-openai` retains its existing keep-alive
extension (`-1` until the final logical request, then `0`); `-k` has no cold-load
effect and adds no pause in this mode. Configure the OpenAI server's context
separately; `-num-ctx` is sent only by the native transport. OpenAI servers should
return token usage with both prompt and completion counts. Without usage, bench
counts streamed content chunks as approximate completion tokens and reports zero
prompt tokens.

### Advanced Example

```
./ollama-bench -model llama3 -epochs 10 -temperature 0.7 -max-tokens 500 -seed 42 -warmup 2 -format csv -output results.csv
```

## Command Line Options

### Decision models

```sh
go run ./cmd/bench -model tev1:latest -decision cases.jsonl -format csv
```

Each JSONL line supplies a request and expected answers; datasets are external:

```json
{"id":"message","dataset":"example","request":{"state":"I am angry.","questions":{"angry":{"type":"noul","instructions":"Is the speaker angry?","criteria":{}}}},"expected":{"angry":{"noul":true}}}
```

Omit `request.model` and `keep_alive`. Each question needs an expectation:
`{"choice":"label"}`, `{"noul":true}`, `{"level":2}` (unique most probable score
class), or `{"min":1.5,"max":2}` (inclusive expected-score range). Optional
`image_files` paths are relative to the JSONL; inline `request.images` also works.

`-epochs` replays the corpus unchanged; `-warmup` counts untimed requests.
`score` reports accuracy; `regression` requires 100%. HTTP/invalid-response errors
fail either mode. Stderr summaries report accuracy, latency percentiles and
requests/questions per second; CSV retains per-request results and input sizes.
CSV separates label `mismatches` from HTTP/invalid-response `error` values.
Summary percentiles use HTTP round-trip latency, including server queueing.
For local warm decision runs, the stderr JSON summary also includes
`size_bytes`, `vram_bytes`, and `num_ctx` from `/api/ps`. The sample is taken
after warmup, or after the measured requests when `-warmup 0`. Benchstat output
also prints the usual model Size/VRAM comment; CSV columns remain per-request.
External endpoints and cold-load runs omit memory because the local Ollama
running-model list would not describe those requests.
Compare identical corpora, model artifacts and settings on the same host. HTTP
latency includes model lookup and request setup, so warm runs capture routing and
metadata-cache improvements as well as inference. Use `-k 0 -concurrency 1` and a
warmup pass (`-warmup` equal to the corpus length) for this comparison. A warm
model does not imply uncached prompts: replay may reuse prefixes; inspect
`cached_input_tokens`. Group latency by input size and question count when
comparing different workloads.

`-concurrency 1` sends back-to-back decision requests; higher values keep up to
that many requests in flight. Cold runs (`-k > 0`) require 1. The chat-only
`-retries` option does not apply to decision mode.
Integration uses the same file via `OLLAMA_TEST_DECISION_FILE`, defaults to
`.cache/decision-data/regression.jsonl` in the repo, and skips when absent.
`OLLAMA_TEST_MODEL` selects the model. Integration requires every case to pass;
use bench in score mode with the broad corpus to evaluate model quality.

### Options

| Option  	| Description | Default |
|----------|-------------|---------|
| -model	| Comma-separated list of models to benchmark	| (required)		|
| -epochs | Total chat requests per model; corpus passes in decision mode | 6 |
| -max-tokens	| Maximum tokens for model response		| 200			|
| -think	| Request thinking on or off; unset sends nothing and the server default applies	| unset		|
| -temperature	| Temperature parameter; unset = server/model default, an explicit value (including 0) is always sent	| unset		|
| -runner	| Pin the runner variant for manifest-list models (native transport only; empty = server default)	| ""		|
| -seed		| Random seed					| 0 (random)		|
| -timeout	| Timeout in seconds				| 300			|
| -p		| Prompt text					| (default story prompt)	|
| -image	| Image file to include in prompt (native transport only)		| 			|
| -k		| Keep-alive duration in seconds		| 0			|
| -format	| Output format (benchstat, csv)		| benchstat		|
| -output	| Output file for results			| "" (stdout)		|
| -warmup	| Number of warmup requests before timing	| 1			|
| -prompt-tokens	| Generate a prompt of exactly N tokens (0 = use -p)	| 0		|
| -decision | External decision JSONL corpus instead of chat | "" |
| -decision-url | External System One endpoint; server manages loading | "" |
| -decision-mode | `score` reports accuracy; `regression` requires 100% | score |
| -concurrency | Maximum in-flight requests for chat or decision mode | 1 |
| -retries | Retries after short chat responses (0 disables retries) | 3 |
| -num-ctx	| Context size (0 = server default)		| 0		|
| -openai	| OpenAI-compatible API base URL		| ""		|
| -api-key	| API key for OpenAI endpoint (or OPENAI_API_KEY)	| ""		|
| -v		| Verbose mode					| false			|
| -debug	| Show debug information			| false			|

## Output Formats

### Benchstat Format (default)

Compatible with Go's benchstat tool for statistical analysis. Uses one value/unit pair per line, standard `ns/op` for timing metrics, and `ns/token` for throughput. Serial chat emits the final attempt of each epoch; concurrent chat emits every attempt with a `/concurrency=N` benchmark dimension and request/attempt comments. Benchstat aggregates repeated samples; per-request rates are not aggregate system throughput.

```
# Model: gemma3 | Params: 4.3B | Quant: Q4_K_M | Family: gemma3 | Size: 4080218931 | VRAM: 4080218931
BenchmarkModel/name=gemma3/step=prefill 1 78125.00 ns/token 12800.00 token/sec
BenchmarkModel/name=gemma3/step=generate 1 19531.25 ns/token 51200.00 token/sec
BenchmarkModel/name=gemma3/step=ttft 1 45123000 ns/op
BenchmarkModel/name=gemma3/step=load 1 1500000000 ns/op
BenchmarkModel/name=gemma3/step=total 1 2861047625 ns/op
```

Use with benchstat:
```
./ollama-bench -model gemma3 -epochs 6 > gemma3.bench
benchstat -col /step gemma3.bench
```

Compare two runs:
```
./ollama-bench -model gemma3 -epochs 6 > before.bench
# ... make changes ...
./ollama-bench -model gemma3 -epochs 6 > after.bench
benchstat before.bench after.bench
```

### CSV Format

Machine-readable comma-separated values (the per-attempt columns described
below are omitted here):

```
NAME,STEP,COUNT,NS_PER_COUNT,TOKEN_PER_SEC,CACHED_PROMPT_COUNT
# Model: gemma3 | Params: 4.3B | Quant: Q4_K_M | Family: gemma3 | Size: 4080218931 | VRAM: 4080218931
gemma3,prefill,128,78125.00,12800.00,
gemma3,generate,512,19531.25,51200.00,
gemma3,ttft,1,45123000,0,
gemma3,load,1,1500000000,0,
gemma3,total,1,2861047625,0,
```

Chat CSV appends these per-attempt columns to the existing six, serial runs
included:

```
CONCURRENCY,REQUEST,ATTEMPT,STATUS,FINISH_REASON,ERROR,PROMPT_TOKENS,OUTPUT_TOKENS,CLIENT_LATENCY_NS,TTFT_NS,REASONING_TOKENS,REASONING_SOURCE
```

Request and attempt indices are zero-based. Each metric row carries its
attempt's metadata; failed attempts have error rows. Serial runs keep their
historical row selection -- the final successful attempt of each request plus
failed attempts -- so columns 0-5 read the same as before. Missing
cache/first-content telemetry uses blank fields, not invented zero
measurements. Model metadata remains a `#` comment; skip comment lines when
reading CSV.

REASONING_SOURCE names where the reasoning count came from: `usage`
(`usage.completion_tokens_details.reasoning_tokens`) or `chunks` (counted from
streamed reasoning/thinking deltas, approximate on speculative engines: a
chunk is not one token). A count of zero with a named source is evidence the
request did not reason; a blank source means the attempt failed before
reporting.

### Chat Run Summary

Metric rows and the `-debug` response text print as each request finishes,
so an interrupted run keeps what it printed so far. Run-wide messages and the
summary wait for the end of the run.

Every measured chat run writes one JSON object with `type: "chat_summary"` to
stderr, alongside any diagnostics. It records the model/API, requested and peak
client concurrency, expected/completed/failed/canceled/unstarted requests,
physical attempts, reported token totals, finish reasons, and completion status.

`output_tokens_per_second` divides output tokens from all successful attempts by
the run's wall time. Without OpenAI usage, the chunk-count fallback makes this
rate approximate. `requests_per_second` counts completed logical
requests against that same clock. Calibration, warmup, reporting, and native
unload are outside the interval. Queueing, HTTP overhead, retries, and any serial
cold-load pauses are inside it. These are end-to-end throughput figures, not
isolated decode rates. Partial runs remain marked incomplete, and failed streams
contribute no guessed token counts.

`attempt_latency_p50_ms`/`attempt_latency_p95_ms` summarize successful physical
attempts, not logical requests spanning retries. `ttft_p50_ms`/`ttft_p95_ms` use
only attempts with first-content timestamps. Both include sample counts; absent
measurements are JSON null. `cached_prompt_tokens` sums only reported cache counts
and `cache_samples` names how many attempts reported them; no telemetry is null.
`reasoning_tokens` sums per-attempt reasoning counts, `reasoning_samples` names
how many attempts reported one, and `approximate_reasoning_tokens` is the
chunk-derived portion; compare these across lanes told the same `-think` value
to verify the servers actually obeyed. Short-response and prompt-size-drift
counts expose mismatched work. Compare these counts and token totals before
interpreting a throughput change.

## Metrics Explained

The tool reports the following metrics for each epoch:

 * **prefill**: Time spent processing the prompt (ns/token)
 * **generate**: Native server generation time per token; on OpenAI endpoints, client time from first content to stream completion per output token
 * **ttft**: Time to first token -- latency from request start to first response content
 * **load**: Model loading time (one-time cost)
 * **total**: Native server total duration, or client HTTP duration for OpenAI endpoints; the summary separately measures client wall time

Additionally, the model info comment line (displayed once per model before epochs) includes:

 * **Params**: Model parameter count (e.g., 4.3B)
 * **Quant**: Quantization level (e.g., Q4_K_M)
 * **Family**: Model family (e.g., gemma3)
 * **Size**: Total model memory in bytes
 * **VRAM**: GPU memory used by the loaded model (when Size > VRAM, the difference is CPU spill)

Decision JSONL cases may include `"cache":{"min":0.95}` (and/or `"max"`) to assert
the reused fraction of input tokens. Run ordered cache scenarios with
`-concurrency 1 -k 0 -warmup 0`; missing telemetry or failed assertions fail the run
in either scoring mode. For a cold-cache first case, unload the model before the
run and use `-epochs 1`. CSV includes `cached_input_tokens` when the server reports it.
