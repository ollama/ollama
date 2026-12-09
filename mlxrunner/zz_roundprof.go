package mlxrunner

// Local round profiler (not for upstream). INK_ROUNDPROF=1 logs the mean
// wall time of each speculative round phase every 100 rounds.

import (
	"cmp"
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"log/slog"
	"os"
	"strings"
	"time"

	"golang.org/x/sys/unix"
)

func threadCPU() time.Duration {
	var ts unix.Timespec
	unix.ClockGettime(unix.CLOCK_THREAD_CPUTIME_ID, &ts)
	return time.Duration(ts.Nano())
}

var roundProfOn = os.Getenv("INK_ROUNDPROF") != ""

// probeSyncProf evaluates each batched round phase before the next starts.
var probeSyncProf = os.Getenv("INK_SYNCPROF") != ""

type roundProf struct {
	names   []string
	sums    map[string]time.Duration
	last    time.Time
	lastCPU time.Duration
	cpu     map[string]time.Duration
	n       int
	cnts    map[string]int
	hist    [10]int
	label   string
	t0      time.Time
	trace   []int64
	// INK_CBTRACE: phase intervals in the command buffers' clock.
	spans  []cbSpan
	spanAt float64
	cbSeen int64
}

type cbSpan struct {
	name       string
	begin, end float64
}

func init() {
	if n := mlx.CBTraceInstall(); n != 0 {
		slog.Info("cbtrace installed", "result", n)
	}
}

// cbReport sums, per phase, the wall time and the time some command buffer
// ran on the GPU, over the spans recorded since the last report.
func (p *roundProf) cbReport() string {
	n := mlx.CBTraceCount()
	type iv struct{ s, e float64 }
	var ivs []iv
	for i := p.cbSeen; i < n; i++ {
		s, e := mlx.CBTraceGet(i)
		if e > s {
			ivs = append(ivs, iv{s, e})
		}
	}
	p.cbSeen = n
	slices.SortFunc(ivs, func(a, b iv) int { return cmp.Compare(a.s, b.s) })
	var merged []iv
	for _, v := range ivs {
		if len(merged) > 0 && v.s <= merged[len(merged)-1].e {
			merged[len(merged)-1].e = max(merged[len(merged)-1].e, v.e)
			continue
		}
		merged = append(merged, v)
	}
	busy := func(a, b float64) float64 {
		t := 0.0
		i, _ := slices.BinarySearchFunc(merged, a, func(v iv, x float64) int { return cmp.Compare(v.e, x) })
		for ; i < len(merged) && merged[i].s < b; i++ {
			t += max(0, min(b, merged[i].e)-max(a, merged[i].s))
		}
		return t
	}
	// head/tail: idle time from a span's start to its first busy instant and
	// from its last busy instant to its end.
	edges := func(a, b float64) (head, tail float64) {
		i, _ := slices.BinarySearchFunc(merged, a, func(v iv, x float64) int { return cmp.Compare(v.e, x) })
		if i >= len(merged) || merged[i].s >= b {
			return b - a, 0
		}
		head = max(0, merged[i].s-a)
		j := i
		for j+1 < len(merged) && merged[j+1].s < b {
			j++
		}
		tail = max(0, b-merged[j].e)
		return
	}
	heads := map[string]float64{}
	tails := map[string]float64{}
	wall := map[string]float64{}
	gpu := map[string]float64{}
	var order []string
	for _, sp := range p.spans {
		if _, ok := wall[sp.name]; !ok {
			order = append(order, sp.name)
		}
		wall[sp.name] += sp.end - sp.begin
		gpu[sp.name] += busy(sp.begin, sp.end)
		h, t := edges(sp.begin, sp.end)
		heads[sp.name] += h
		tails[sp.name] += t
	}
	var b strings.Builder
	var tw, tg float64
	for _, k := range order {
		tw += wall[k]
		tg += gpu[k]
		fmt.Fprintf(&b, "%s=%.2f/%.2f(h%.2f,t%.2f) ", k, wall[k]*1e3/100, gpu[k]*1e3/100, heads[k]*1e3/100, tails[k]*1e3/100)
	}
	fmt.Fprintf(&b, "| round=%.2f gpu=%.2f idle=%.2f cbs=%d", tw*1e3/100, tg*1e3/100, (tw-tg)*1e3/100, len(ivs))
	p.spans = p.spans[:0]
	return b.String()
}

var roundTraceOn = os.Getenv("INK_ROUNDTRACE") != ""

func (p *roundProf) count(name string, v int) {
	if !roundProfOn {
		return
	}
	if p.cnts == nil {
		p.cnts = map[string]int{}
	}
	p.cnts[name] += v
	if name == "drafted" && v < 10 {
		p.hist[v]++
	}
}

var rprof = &roundProf{sums: map[string]time.Duration{}}

var bprof = &roundProf{sums: map[string]time.Duration{}, label: "batchprof"}

func (p *roundProf) start() {
	if roundProfOn {
		if mlx.CBTraceOn {
			t := mlx.CBTraceNow()
			if p.spanAt != 0 && t-p.spanAt < 0.5 {
				p.spans = append(p.spans, cbSpan{"between", p.spanAt, t})
			}
			p.spanAt = t
		}
		p.last = time.Now()
		p.t0 = p.last
		p.lastCPU = threadCPU()
	}
}

func (p *roundProf) mark(name string) {
	if !roundProfOn {
		return
	}
	now := time.Now()
	if _, ok := p.sums[name]; !ok {
		p.names = append(p.names, name)
	}
	p.sums[name] += now.Sub(p.last)
	p.last = now
	if mlx.CBTraceOn {
		t := mlx.CBTraceNow()
		p.spans = append(p.spans, cbSpan{name, p.spanAt, t})
		p.spanAt = t
	}
	c := threadCPU()
	if p.cpu == nil {
		p.cpu = map[string]time.Duration{}
	}
	p.cpu[name] += c - p.lastCPU
	p.lastCPU = c
}

func (p *roundProf) end() {
	if !roundProfOn {
		return
	}
	p.n++
	if roundTraceOn && p.label == "" {
		p.trace = append(p.trace, p.t0.UnixMicro(), time.Now().UnixMicro())
		if len(p.trace) >= 400 {
			slog.Info("roundtrace", "us", fmt.Sprint(p.trace))
			p.trace = p.trace[:0]
		}
	}
	if p.n%100 == 0 {
		var b strings.Builder
		var tot time.Duration
		for _, k := range p.names {
			tot += p.sums[k]
			fmt.Fprintf(&b, "%s=%.2f/%.2f ", k, p.sums[k].Seconds()*1e3/float64(p.n), p.cpu[k].Seconds()*1e3/float64(p.n))
		}
		lbl := p.label
		if lbl == "" {
			lbl = "roundprof"
		}
		if mlx.CBTraceOn {
			slog.Info(lbl+"_gpu", "ms", p.cbReport())
		}
		slog.Info(lbl, "rounds", p.n, "ms", b.String(), "total", fmt.Sprintf("%.2f", tot.Seconds()*1e3/float64(p.n)),
			"drafted", fmt.Sprintf("%.2f", float64(p.cnts["drafted"])/float64(p.n)), "accepted", fmt.Sprintf("%.2f", float64(p.cnts["accepted"])/float64(p.n)), "hist", fmt.Sprint(p.hist), "cnts", fmt.Sprint(p.cnts))
	}
}

// probeRoundSync waits for the draft before the cut, to time its GPU work
// (INK_RSYNC). PROBE
var probeRoundSync = os.Getenv("INK_RSYNC") != ""

var probeDraftGraphDone bool // PROBE
