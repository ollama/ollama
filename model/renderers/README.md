# Renderers and parsers

When you provide tools to a supported local model, Ollama automatically
constrains the syntax of tool calls. The model still chooses whether to call
a tool, which tool to use, and what arguments to supply. If the automatic
grammar fails to load, Ollama logs a warning and continues without it.
An explicit `format` takes precedence.

## Adding constrained tool calling

1. Register the [renderer](renderer.go) and [parser](../parsers/parsers.go).
   Render past calls in the model's native syntax. List the markers the
   parser needs in `PreservedTokens` and handle markers split across chunks
   in `Add`.
2. Implement `ToolCallGrammar(prompt string, canPrefill bool) (grammar, prefix string)`
   on the parser. Return two empty strings when no tools are available.
   Check the final prompt after truncation. If it already opens a thought
   and `canPrefill` is true, return that exact opening as the prefix so the
   runner can reuse the same grammar. Without prefix support, start the
   grammar inside the thought. See [Gemma 4](../parsers/gemma4_grammar.go).
3. [Round-trip a rendered call](../../mlxrunner/toolgrammar_test.go) through the
   grammar and parser, both whole and one byte at a time. Cover thinking,
   follow-ups after tool results, and literal markers inside arguments.

## Performance

Keep the grammar independent of the tool list so the runner can reuse the
compiled rules. Use direct tail recursion for text and strings, including
partial markers that turn out to be ordinary text. Even an empty rule after
the recursive call can grow the stack with every character. Avoid nested
repetitions. Measure cold compilation separately and compare throughput at
the start and end of a long response with tools offered but unused.

On MLX, set `OLLAMA_DEBUG=1` and look for the `compile` duration in the
`tool call format grammar` log entry. Compare the first request with the
first follow-up after a tool result to check that the grammar is reused.
