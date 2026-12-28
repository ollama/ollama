# Scheduler

`sched.go` decides which models are loaded, on which GPU, and how much context
each one gets.

The main rule: **a model gets the longest context that fits, up to its maximum.**
Agents need long contexts, so this comes before keeping several models loaded.

## Loading a model

1. If the model is already loaded with settings that suit the request, use it. A
   request that doesn't set a context length doesn't use a model that was loaded with
   a shorter one. Otherwise it waits its turn, because models load one at a time.
2. Start llama-server on the GPU with the most free memory. llama-server measures
   what fits and picks the context. The scheduler doesn't estimate how much memory
   a model needs.
3. If the full context doesn't fit on one GPU, try all of them together.
4. If it still doesn't fit and other models are loaded, unload one and try again.
5. With nothing left to unload, load the model with the context that does fit.

A model is unloaded 5 minutes after its last request (`OLLAMA_KEEP_ALIVE`). With a
negative `keep_alive`, it stays until another model needs the room.

## Context length

| When | Context |
| --- | --- |
| A length is set (`num_ctx` or `OLLAMA_CONTEXT_LENGTH`) | That length |
| The model fits on the GPU | The most that fits |
| Even the minimum doesn't fit on the GPU, or `num_gpu` keeps part of the model off it | The minimum: 4k, or 16k for requests with tools. Part of the model runs on the CPU |
| There is no GPU, or `num_gpu` is 0 | The most that fits in half of the RAM, or the minimum |

For example, Gemma 4 e4b gets 4k on a 4 GB card, 26k on 6 GB, and its full 131k on
8 GB.

Embedding and decision models follow the same rules. With `OLLAMA_NUM_PARALLEL`, this
is the context of each request. In a container with a memory limit, models without a
GPU, or on one that shares the RAM, stay within the limit.

## Multiple models

A second model loads next to the first only if it gets its full context. To make
room, the scheduler unloads the idle model with the shortest `keep_alive`, or the one
used longest ago if that's the same for all. If all of them are busy, it waits for one
to finish. New requests for that one then wait for their turn, so a busy model can't
keep another from loading. If the room isn't needed anymore, for example because the
waiting request was canceled, the busy model stays and takes requests again.

RAG apps use an embedding model and a chat model for every question. If the two don't
fit together with their full context, they are reloaded each time, which takes
seconds. Setting a context length that leaves room for both avoids that. This should
be uncommon for agents.

By default, up to three models per GPU can be loaded. `OLLAMA_MAX_LOADED_MODELS` sets
a different total.

## Running out of memory

Other apps can use GPU memory too, so a model can still run out.

**While loading,** the scheduler unloads another model and tries again. If there is
none, llama-server measures again what fits, and leaves twice as much memory free:
2 GB, then 4 GB, and so on. If the first of these isn't enough, the part of a model
that reads images can move to the CPU, where it's slow. If none of that helps, the
user sees:

```
Error: 500 Internal Server Error: not enough memory to load gemma4:12b with a context length of 4096
```

**While answering,** the request fails and the loaded models are unloaded. If only
one was loaded, its next load leaves twice as much memory free. The user sees:

```
Error: 500 Internal Server Error: llama-server completion error: out of memory: Compute error.
```

All other loads start from scratch, for example after the model was idle. If the user
set the context length, it never changes.

## MLX

MLX allocates a model's context as a chat gets longer, and only knows how much memory
that takes once the model has loaded. So a model first loads next to the others if it
fits there itself. If its full context doesn't fit too, the scheduler unloads one of
them at a time until it does. A model that loads after it can still take memory that its
context hasn't used yet.

`ollama ps` shows how long the context can get before the GPU runs out of memory, and
`ollama launch` gives agents that number. The MLX runner works it out when it loads a
model: it measures how much memory each token needs, and divides what is left on the
GPU by that, without the memory that `OLLAMA_GPU_OVERHEAD` reserves. For example, Qwen
3.8 27B shows 37k on a 32 GB M6 and 205k on a 64 GB M5 Pro. It never shows less than
16k, because agents need that. Longer chats still work, but slow down once memory is
short.

MLX can't run part of a model on the CPU, so if the model doesn't fit after unloading
the others, the user sees:

```
Error: 500 Internal Server Error: model requires 6.9 GiB but only 4.8 GiB are available (after 512.0 MiB overhead)
```

## More

- [Fitting the context to memory](../llama/README.md#fitting-the-context-to-memory):
  what Ollama passes to llama-server, and how much memory it leaves free.
- `ollama ps` shows each model's context, and how much of it is on the GPU.
- `OLLAMA_DEBUG=1 ollama serve` logs each decision.
