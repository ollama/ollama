package mlxrunner

// Local probe (not for upstream): INK_TIMELINE=<path> logs each prefill
// chunk and decode round as "start_s end_s kind a b c".

import (
	"fmt"
	"os"
	"sort"
	"strconv"
	"time"

	"github.com/ollama/ollama/mlx"
)

var timelineTokens int

var (
	timelineFile  *os.File
	timelineEpoch = time.Now()
)

func init() {
	if path := os.Getenv("INK_TIMELINE"); path != "" {
		timelineFile, _ = os.Create(path)
	}
}

// INK_GPUBUSY=<lanes> logs, every 300 consecutive decode rounds of that many
// lanes, GPU busy time (union of command-buffer intervals) and wall time per
// round. Needs INK_CBTRACE=1. PROBE
var (
	probeGPUBusyLanes, _ = strconv.Atoi(os.Getenv("INK_GPUBUSY"))
	gpuBusyFrom          int64 = -1
	gpuBusyRounds        int
	gpuBusyStart         time.Time
)

func gpuBusyRound(lanes int) {
	if probeGPUBusyLanes == 0 {
		return
	}
	if lanes != probeGPUBusyLanes {
		gpuBusyFrom = -1
		return
	}
	if gpuBusyFrom < 0 {
		gpuBusyFrom, gpuBusyRounds, gpuBusyStart = mlx.CBTraceCount(), 0, time.Now()
		return
	}
	gpuBusyRounds++
	if gpuBusyRounds < 300 {
		return
	}
	wall := time.Since(gpuBusyStart).Seconds()
	from, to := gpuBusyFrom, mlx.CBTraceCount()
	time.Sleep(50 * time.Millisecond) // let the last buffers record their times
	type iv struct{ s, e float64 }
	var ivs []iv
	for i := from; i < to; i++ {
		s, e := mlx.CBTraceGet(i)
		if e > s {
			ivs = append(ivs, iv{s, e})
		}
	}
	sort.Slice(ivs, func(i, j int) bool { return ivs[i].s < ivs[j].s })
	var busy, curS, curE float64
	for i, v := range ivs {
		if i == 0 || v.s > curE {
			busy += curE - curS
			curS, curE = v.s, v.e
		} else if v.e > curE {
			curE = v.e
		}
	}
	busy += curE - curS
	fmt.Printf("gpubusy lanes=%d rounds=%d buffers=%d busy_ms_per_round=%.2f wall_ms_per_round=%.2f\n",
		lanes, gpuBusyRounds, to-from, busy*1e3/float64(gpuBusyRounds), wall*1e3/float64(gpuBusyRounds))
	gpuBusyFrom = -1
}

func timeline(kind string, a, b, c int, start time.Time) {
	if kind == "decode" {
		gpuBusyRound(a)
	}
	if timelineFile == nil {
		return
	}
	fmt.Fprintf(timelineFile, "%.4f %.4f %s %d %d %d\n", start.Sub(timelineEpoch).Seconds(), time.Since(timelineEpoch).Seconds(), kind, a, b, c)
}

// INK_KPROF=<lanes> profiles the 300th decode round with that many lanes
// (with MLX_MAX_OPS_PER_BUFFER=1 and INK_CBTRACE=1), printing kernel GPU
// time by name to stdout.
var (
	probeKProfLanes, _ = strconv.Atoi(os.Getenv("INK_KPROF"))
	probeKProfSeen     int
)

type kprofRound struct{ from int64 }

func probeKProfRound(lanes int) *kprofRound {
	if probeKProfLanes == 0 || lanes != probeKProfLanes {
		return nil
	}
	probeKProfSeen++
	if probeOpCount && probeKProfSeen >= 300 && probeKProfSeen < 310 {
		if probeKProfSeen == 300 {
			mlx.OpCountStart()
		}
		return &kprofRound{}
	}
	if probeKProfSeen != 300 {
		return nil
	}
	time.Sleep(30 * time.Millisecond)
	mlx.DispatchHistStart()
	return &kprofRound{from: mlx.CBTraceCount()}
}

var probeOpCount = os.Getenv("INK_OPCOUNT") != ""

func (k *kprofRound) done() {
	if k == nil {
		return
	}
	if probeOpCount {
		if probeKProfSeen < 309 {
			return
		}
		fmt.Print("opcount over 10 rounds\n")
		fmt.Print(mlx.OpCountReport())
		fmt.Print(mlx.ZZInputReport())
		return
	}
	fmt.Print(mlx.DispatchHistStop())
	time.Sleep(60 * time.Millisecond)
	kprofPrint("round", k.from, mlx.CBTraceCount())
}

func kprofPrint(label string, from, to int64) {
	type agg struct {
		n   int
		sum float64
	}
	by := map[string]*agg{}
	var total, first, last float64
	for i := from; i < to; i++ {
		s, e := mlx.CBTraceGet(i)
		if i == from {
			first = s
		}
		last = max(last, e)
		name := mlx.CBTraceName(i)
		if name == "" {
			name = "(none)"
		}
		a := by[name]
		if a == nil {
			a = &agg{}
			by[name] = a
		}
		a.n++
		a.sum += e - s
		total += e - s
	}
	names := make([]string, 0, len(by))
	for k := range by {
		names = append(names, k)
	}
	sort.Slice(names, func(i, j int) bool { return by[names[i]].sum > by[names[j]].sum })
	fmt.Printf("kprof %s: %d buffers, busy %.2f ms, span %.2f ms\n", label, to-from, total*1e3, (last-first)*1e3)
	for _, k := range names {
		a := by[k]
		fmt.Printf("  %8.1f us  n=%4d  %6.1f us/each  %s\n", a.sum*1e6, a.n, a.sum*1e6/float64(a.n), k)
	}
}

// INK_KPROF_PREFILL=<n> profiles the nth first prompt chunk the same way.
var (
	probeKProfPrefill, _ = strconv.Atoi(os.Getenv("INK_KPROF_PREFILL"))
	probeKProfPrefillN   int
)

var probeKProfTail = os.Getenv("INK_KPROF_TAIL") != "" // PROBE: profile every later chunk

func probeKProfPrefillStart(before int) *kprofRound {
	if probeKProfTail && before != 0 {
		time.Sleep(30 * time.Millisecond)
		if probeOpCount {
			mlx.OpCountStart()
		}
		return &kprofRound{from: mlx.CBTraceCount()}
	}
	if probeOpCountPrefill && before == 0 { // PROBE
		mlx.OpCountStart()
		return &kprofRound{from: -1}
	}
	if probeKProfPrefill == 0 || before != 0 {
		return nil
	}
	probeKProfPrefillN++
	if probeKProfPrefillN != probeKProfPrefill {
		return nil
	}
	time.Sleep(30 * time.Millisecond)
	return &kprofRound{from: mlx.CBTraceCount()}
}

func (k *kprofRound) donePrefill() {
	if k == nil {
		return
	}
	if k.from == -1 { // PROBE
		fmt.Print("opcount prefill\n")
		fmt.Print(mlx.OpCountReport())
		probeOpCountPrefill = false
		return
	}
	time.Sleep(3 * time.Second)
	kprofPrint("prefill", k.from, mlx.CBTraceCount())
	if probeKProfTail && probeOpCount {
		fmt.Print("opcount tail\n")
		fmt.Print(mlx.OpCountReport())
	}
}

var probeNoJoint = os.Getenv("INK_NOJOINT") != "" // PROBE

var probeJointTime = os.Getenv("INK_JOINTTIME") != "" // PROBE

var probeOpCountPrefill = os.Getenv("INK_OPCOUNT_PREFILL") != "" // PROBE
