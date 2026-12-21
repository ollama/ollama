# How the scheduler works

The [scheduler](sched.go) gives each request a runner, a process that holds
a model in memory. Several requests can share one runner.

One event loop owns the queue and tracks which runners are in use. Workers
check health, load models, and close processes so the loop stays responsive.
After each event, the loop checks idle timers and revisits the front of the
queue.

## The life of a request

1. **Check for reuse.** A request can skip the queue if a compatible runner
   is already loaded and passes a health check.
2. **Queue a load.** Requests that need a new runner wait in arrival order.
   Only one model loads at a time. The request at the front keeps its place
   while it waits for space or retries.
3. **Make room if needed.** The scheduler unloads an idle runner. If all
   runners are busy, it waits for the first one to become idle. If a model
   won’t fit alongside the others, the worker closes the failed process.
   The next attempt starts a fresh process after space opens up.
4. **Release the runner.** Each request holds a reference to its runner
   until it finishes. The last release starts the keep-alive timer. The
   model stays loaded for reuse until the timer expires or another model
   needs the space.

## Examples

Suppose Ollama can keep two models loaded at once. The keep-alive is
2 seconds for `llama3.2` and 20 seconds for `gemma3`.

| What happens | How the scheduler handles it |
| --- | --- |
| Two requests share `llama3.2`. One finishes. | The runner stays busy. Its 2-second timer starts when the second request finishes. |
| Both models are idle when a request for `qwen3` arrives. | Ollama unloads `llama3.2` because it has the shorter keep-alive, then loads `qwen3`. |
| Both models are busy when `qwen3` arrives. The last `gemma3` request finishes first. | Ollama unloads `gemma3` as soon as it becomes idle. It can load `qwen3` while `llama3.2` keeps running. |
| The client cancels while `qwen3` waits for space. | Ollama removes the request from the queue. Neither runner needs to unload for it. |
| A new `gemma3` process reports that it won’t fit alongside an idle `llama3.2`. | Ollama closes the failed process, unloads `llama3.2`, then retries `gemma3` with a fresh process. |
| The load queue is full. | A request for a new model gets HTTP 503. A compatible request for a loaded model can still skip the queue after a successful health check. |

## Reading the logs

Look for `msg=scheduler`. Each load attempt reports its wait time separately
from the time spent loading. Here, Ollama reached `OLLAMA_MAX_LOADED_MODELS`
and unloaded an idle runner. The second request waited 120 ms, then loaded
its model in 840 ms.

```text
msg=scheduler event=unloaded runner_id=1 reason=max_loaded_models unload_ms=95 waited_for_vram=true
msg=scheduler event=load_start request_id=2 wait_ms=120 resident=0
msg=scheduler event=loaded request_id=2 runner_id=2 load_ms=840 resident=1 vram_bytes=4294967296
```

Set `OLLAMA_DEBUG=1` to see queueing, reuse, cancellations, and idle timers.
IDs are local to the scheduler. A runner takes the ID of the request that
loaded it. Scheduler events omit model names, paths, prompts, responses,
and raw backend errors.
