package metrics

import (
	"bytes"
	"fmt"
	"io"
	"maps"
	"slices"
	"sort"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/version"
)

// started is close enough to the start of the server, as it is set at startup.
var started = time.Now()

const ContentType = "text/plain; version=0.0.4; charset=utf-8"

var (
	statuses = [...]int{200, 400, 404, 499, 500, 503}

	durationBuckets   = []float64{0.3, 0.5, 0.8, 1, 1.5, 2, 2.5, 5, 10, 15, 20, 30, 40, 50, 60, 120, 240, 480, 960, 1920, 7680}
	firstTokenBuckets = []float64{0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1, 2.5, 5, 7.5, 10, 20, 40, 80, 160, 640, 2560}
	perTokenBuckets   = []float64{0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1, 0.25, 0.5, 1}
)

// Metrics holds the counts served at /metrics. The zero value is ready to use.
// Label values are fixed here so that a client can never add a series, except
// for models and usage, which need an installed model to load or respond.
type Metrics struct {
	running, waiting atomic.Int64
	requests         [len(statuses)]atomic.Uint64

	duration, firstToken, perToken histogram

	promptTokens, cachedTokens, completionTokens atomic.Uint64

	loaded, loadFailed atomic.Uint64

	mu     sync.Mutex
	models map[uint64]loadedModel
	usage  map[modelKey]ModelUsage
	http   map[httpKey]uint64
}

type loadedModel struct {
	name string
	size func() (total, vram uint64)
}

type memory struct{ gpu, cpu uint64 }

type histogram struct {
	counts [23]atomic.Uint64
	sum    atomic.Int64
}

func (h *histogram) observe(buckets []float64, d time.Duration) {
	h.counts[sort.SearchFloat64s(buckets, d.Seconds())].Add(1)
	h.sum.Add(int64(d))
}

func (m *Metrics) countStatus(status int) {
	i := sort.SearchInts(statuses[:], status)
	if i == len(statuses) || statuses[i] != status {
		switch {
		case status < 400:
			status = 200
		case status < 500:
			status = 400
		default:
			status = 500
		}
		i = sort.SearchInts(statuses[:], status)
	}
	m.requests[i].Add(1)
}

// memory adds up models by name, as two can have the same one for a while when
// a model is replaced, and Prometheus rejects a page with duplicate series.
func (m *Metrics) memory() (sum memory, byModel map[string]memory) {
	m.mu.Lock()
	defer m.mu.Unlock()
	byModel = make(map[string]memory)
	for _, model := range m.models {
		total, vram := model.size()
		cpu := total - min(total, vram)
		sum.gpu += vram
		sum.cpu += cpu
		mem := byModel[model.name]
		mem.gpu += vram
		mem.cpu += cpu
		byModel[model.name] = mem
	}
	return sum, byModel
}

// Write writes every metric in the Prometheus text format.
func (m *Metrics) Write(w io.Writer) error {
	var b bytes.Buffer
	header := func(name, kind, help string) {
		fmt.Fprintf(&b, "# HELP ollama_%s %s\n# TYPE ollama_%s %s\n", name, help, name, kind)
	}
	value := func(name, kind, help string, v any) {
		header(name, kind, help)
		fmt.Fprintf(&b, "ollama_%s %d\n", name, v)
	}
	seconds := func(name, help string, h *histogram, buckets []float64) {
		header(name, "histogram", help)
		var count uint64
		for i := range len(buckets) + 1 {
			le := "+Inf"
			if i < len(buckets) {
				le = strconv.FormatFloat(buckets[i], 'g', -1, 64)
			}
			count += h.counts[i].Load()
			fmt.Fprintf(&b, "ollama_%s_bucket{le=%q} %d\n", name, le, count)
		}
		fmt.Fprintf(&b, "ollama_%s_sum %g\n", name, time.Duration(h.sum.Load()).Seconds())
		fmt.Fprintf(&b, "ollama_%s_count %d\n", name, count)
	}

	value("requests_running", "gauge", "Requests being processed by a model.", m.running.Load())
	value("requests_waiting", "gauge", "Requests waiting for a model to load or for a free slot.", m.waiting.Load())

	header("requests_total", "counter", "Finished requests by HTTP status. 499 is a request the client canceled.")
	for i, status := range statuses {
		fmt.Fprintf(&b, "ollama_requests_total{status=\"%d\"} %d\n", status, m.requests[i].Load())
	}

	seconds("request_duration_seconds", "Time from receiving a request to finishing it, for successful requests.", &m.duration, durationBuckets)
	seconds("time_to_first_token_seconds", "Time from receiving a request to its first token, including loading the model.", &m.firstToken, firstTokenBuckets)
	seconds("time_per_output_token_seconds", "Average time per generated token for each request.", &m.perToken, perTokenBuckets)

	value("prompt_tokens_total", "counter", "Prompt tokens, including cached ones.", m.promptTokens.Load())
	value("cached_tokens_total", "counter", "Prompt tokens reused from the cache.", m.cachedTokens.Load())
	value("completion_tokens_total", "counter", "Generated tokens.", m.completionTokens.Load())

	header("model_loads_total", "counter", "Model loads by outcome.")
	fmt.Fprintf(&b, "ollama_model_loads_total{outcome=\"success\"} %d\n", m.loaded.Load())
	fmt.Fprintf(&b, "ollama_model_loads_total{outcome=\"error\"} %d\n", m.loadFailed.Load())

	mem, byModel := m.memory()
	header("memory_bytes", "gauge", "Memory used by loaded models.")
	fmt.Fprintf(&b, "ollama_memory_bytes{device=\"gpu\"} %d\n", mem.gpu)
	fmt.Fprintf(&b, "ollama_memory_bytes{device=\"cpu\"} %d\n", mem.cpu)

	header("model_memory_bytes", "gauge", "Memory used by each loaded model.")
	for _, name := range slices.Sorted(maps.Keys(byModel)) {
		fmt.Fprintf(&b, "ollama_model_memory_bytes{model=%q,device=\"gpu\"} %d\n", name, byModel[name].gpu)
		fmt.Fprintf(&b, "ollama_model_memory_bytes{model=%q,device=\"cpu\"} %d\n", name, byModel[name].cpu)
	}

	header("build_info", "gauge", "Start time of the server in Unix seconds, by version.")
	fmt.Fprintf(&b, "ollama_build_info{version=%q} %d\n", version.Version, started.Unix())

	m.writeModelUsage(&b)
	m.writeHTTP(&b)

	_, err := w.Write(b.Bytes())
	return err
}
