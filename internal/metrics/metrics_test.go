package metrics

import (
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/version"
)

func scrape(t *testing.T, m *Metrics) string {
	t.Helper()
	var b strings.Builder
	if err := m.Write(&b); err != nil {
		t.Fatal(err)
	}
	return b.String()
}

func TestWrite(t *testing.T) {
	var m Metrics
	_, r := m.Start(t.Context())
	r.Wait()()
	r.FirstToken()
	r.Done(10, 4, 5, 100*time.Millisecond)
	r.Finish(200)
	r.ModelLoaded("a", func() (uint64, uint64) { return 100, 70 })

	got := scrape(t, &m)
	for _, want := range []string{
		"# HELP ollama_requests_running Requests being processed by a model.\n# TYPE ollama_requests_running gauge\nollama_requests_running 0\n",
		`ollama_requests_total{status="200"} 1`,
		`ollama_requests_total{status="503"} 0`,
		`ollama_time_to_first_token_seconds_bucket{le="0.001"} 1`,
		`ollama_time_per_output_token_seconds_bucket{le="0.015"} 0`,
		`ollama_time_per_output_token_seconds_bucket{le="0.02"} 1`,
		`ollama_time_per_output_token_seconds_bucket{le="+Inf"} 1`,
		"ollama_time_per_output_token_seconds_sum 0.02\nollama_time_per_output_token_seconds_count 1\n",
		"ollama_prompt_tokens_total 10",
		"ollama_cached_tokens_total 4",
		"ollama_completion_tokens_total 5",
		`ollama_model_loads_total{outcome="success"} 1`,
		`ollama_memory_bytes{device="gpu"} 70`,
		`ollama_memory_bytes{device="cpu"} 30`,
		`ollama_build_info{version="` + version.Version + `"} `,
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in\n%s", want, got)
		}
	}
}

func TestMemoryByModel(t *testing.T) {
	var m Metrics
	_, r := m.Start(t.Context())
	size := func() (uint64, uint64) { return 100, 70 }
	unload := r.ModelLoaded("a", size)
	r.ModelLoaded("a", size)
	r.ModelLoaded("b", size)

	check := func(gpu, cpu string) {
		t.Helper()
		got := scrape(t, &m)
		for _, want := range []string{
			`ollama_model_memory_bytes{model="a",device="gpu"} ` + gpu + "\n",
			`ollama_model_memory_bytes{model="a",device="cpu"} ` + cpu + "\n",
			`ollama_model_memory_bytes{model="b",device="gpu"} 70` + "\n",
		} {
			if strings.Count(got, want) != 1 {
				t.Errorf("want one %q in\n%s", want, got)
			}
		}
		if n := strings.Count(got, `ollama_model_memory_bytes{model="a"`); n != 2 {
			t.Errorf("got %d series for a, want 2", n)
		}
	}
	check("140", "60")
	unload()
	check("70", "30")
}

func TestTokenCountsOnFinish(t *testing.T) {
	var m Metrics
	check := func(step string, prompt, cached, completion uint64) {
		t.Helper()
		p, c, n := m.promptTokens.Load(), m.cachedTokens.Load(), m.completionTokens.Load()
		if p != prompt || c != cached || n != completion {
			t.Errorf("%s: prompt %d, cached %d, completion %d; want %d, %d, %d", step, p, c, n, prompt, cached, completion)
		}
	}

	_, r := m.Start(t.Context())
	r.Done(10, 4, 5, time.Second)
	check("before finish", 0, 0, 0)
	r.Fail(500) // The stream already sent a 200 when parsing failed.
	r.Finish(200)
	check("failed stream", 0, 0, 0)

	_, r = m.Start(t.Context())
	r.Done(10, 4, 5, time.Second)
	r.Finish(500)
	check("failed request", 0, 0, 0)

	_, r = m.Start(t.Context())
	r.Done(10, 4, 5, time.Second)
	r.Wait()()
	r.Done(12, 8, 3, time.Second)
	r.Finish(200)
	check("two completions", 22, 12, 8)
}

func TestStatus(t *testing.T) {
	for status, want := range map[int]string{200: "200", 206: "200", 404: "404", 413: "400", 499: "499", 502: "500", 503: "503", 999: "500"} {
		var m Metrics
		_, r := m.Start(t.Context())
		r.Finish(status)
		if got := scrape(t, &m); !strings.Contains(got, `ollama_requests_total{status="`+want+`"} 1`) {
			t.Errorf("%d was not counted as %s", status, want)
		}
	}
}

func TestRunningAndWaiting(t *testing.T) {
	var m Metrics
	_, r := m.Start(t.Context())
	check := func(step string, running, waiting int64) {
		t.Helper()
		if m.running.Load() != running || m.waiting.Load() != waiting {
			t.Errorf("%s: running %d, waiting %d; want %d, %d", step, m.running.Load(), m.waiting.Load(), running, waiting)
		}
	}
	check("parsing", 0, 0)
	loaded := r.Wait()
	check("loading", 0, 1)
	loaded()
	check("loaded", 1, 0)
	slot := r.Wait()
	check("waiting for a slot", 0, 1)
	working := r.Work()
	check("one part running, one waiting", 1, 0)
	working()
	check("the other part still waiting", 0, 1)
	r.Finish(200)
	check("finished", 0, 0)
	slot()
	check("late", 0, 0)
}
