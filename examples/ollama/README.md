# Ollama: the grammar in /v1/models

- Upstream: `ollama/ollama`, tip `6d9b5e7` (main).
- Deliverable: `models-metadata.patch`.
- Integration point: `ToListCompletion` in `openai/openai.go`, the OpenAI-shaped listing the
  `/v1/models` middleware returns. `/api/tags` is unchanged.
- Behavior: `openai.Model` gains `describedby`, filled with the grammar's OCI descriptor, and
  `CheckModel` logs a warning per key outside the grammar. The oracle
  (`openai/models_metadata.go`) also exposes `CheckGrammar` for a facts document. It never panics.
- Verification: `go build ./openai/` and
  `go test ./openai/ -run 'Grammar|ToListCompletion'` pass, including the new
  `openai/models_metadata_test.go`.

- Draft PR: https://github.com/ollama/ollama/pull/20139
