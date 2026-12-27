package metrics

import (
	"bytes"
	"cmp"
	"fmt"
	"maps"
	"slices"
	"time"
)

type modelKey struct{ model, reason string }

// ModelUsage is the work done for one or more complete responses of a model.
type ModelUsage struct {
	PromptTokens, CachedTokens, CompletionTokens int
	Total, Load, Prompt, Completion              time.Duration
}

// AddModelUsage records a complete response. Only call it once a model has
// answered, so that names of models that don't exist never add a series.
func (m *Metrics) AddModelUsage(model, reason string, u ModelUsage) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.usage == nil {
		m.usage = make(map[modelKey]ModelUsage)
	}
	k := modelKey{model, reason}
	sum := m.usage[k]
	sum.PromptTokens += u.PromptTokens
	sum.CachedTokens += u.CachedTokens
	sum.CompletionTokens += u.CompletionTokens
	sum.Total += u.Total
	sum.Load += u.Load
	sum.Prompt += u.Prompt
	sum.Completion += u.Completion
	m.usage[k] = sum
}

func (m *Metrics) writeModelUsage(b *bytes.Buffer) {
	m.mu.Lock()
	usage := maps.Clone(m.usage)
	m.mu.Unlock()

	keys := slices.SortedFunc(maps.Keys(usage), func(a, b modelKey) int {
		return cmp.Or(cmp.Compare(a.model, b.model), cmp.Compare(a.reason, b.reason))
	})
	for _, f := range []struct {
		name, help string
		value      func(ModelUsage) any
	}{
		{"prompt_eval_total", "Prompt tokens by model, including cached ones.", func(u ModelUsage) any { return u.PromptTokens }},
		{"prompt_eval_cached_total", "Prompt tokens reused from the cache by model.", func(u ModelUsage) any { return u.CachedTokens }},
		{"prompt_eval_duration_seconds_total", "Time spent evaluating prompts by model.", func(u ModelUsage) any { return u.Prompt.Seconds() }},
		{"eval_total", "Generated tokens by model.", func(u ModelUsage) any { return u.CompletionTokens }},
		{"eval_duration_seconds_total", "Time spent generating tokens by model.", func(u ModelUsage) any { return u.Completion.Seconds() }},
		{"load_duration_seconds_total", "Time requests spent waiting for their model to load.", func(u ModelUsage) any { return u.Load.Seconds() }},
		{"total_duration_seconds_total", "Total time of complete responses by model.", func(u ModelUsage) any { return u.Total.Seconds() }},
	} {
		fmt.Fprintf(b, "# HELP ollama_%s %s\n# TYPE ollama_%s counter\n", f.name, f.help, f.name)
		for _, k := range keys {
			fmt.Fprintf(b, "ollama_%s{model=%q,reason=%q} %v\n", f.name, k.model, k.reason, f.value(usage[k]))
		}
	}
}
