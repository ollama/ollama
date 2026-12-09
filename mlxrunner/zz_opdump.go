package mlxrunner

// Local probe (not for upstream): per-command-buffer GPU durations of one
// batched draft, for MLX_MAX_OPS_PER_BUFFER=1 runs with INK_CBTRACE and
// INK_SYNCPROF set. INK_OPDUMP=<path> writes the draft graph and durations.

import (
	"fmt"
	"os"
	"time"

	"github.com/ollama/ollama/mlx"
)

var (
	probeOpDumpPath  = os.Getenv("INK_OPDUMP")
	probeOpDumpCalls int
)

type opDump struct {
	f     *os.File
	start int64
}

func probeOpDump(lanes int) *opDump {
	if probeOpDumpPath == "" || lanes < 4 {
		return nil
	}
	probeOpDumpCalls++
	if probeOpDumpCalls != 300 {
		return nil
	}
	f, err := os.Create(probeOpDumpPath)
	if err != nil {
		return nil
	}
	return &opDump{f: f, start: -1}
}

func (d *opDump) graph(outputs ...*mlx.Array) {
	mlx.PrintGraphTo(probeOpDumpPath+".graph", outputs...)
	time.Sleep(5 * time.Millisecond)
	d.start = mlx.CBTraceCount()
}

func (d *opDump) cut(name string) {
	if d == nil {
		return
	}
	time.Sleep(5 * time.Millisecond)
	end := mlx.CBTraceCount()
	total := 0.0
	for i := d.start; i < end; i++ {
		s, e := mlx.CBTraceGet(i)
		fmt.Fprintf(d.f, "%s %d %.2f\n", name, i-d.start, (e-s)*1e6)
		total += e - s
	}
	fmt.Fprintf(d.f, "# %s total %.1f us over %d buffers\n", name, total*1e6, end-d.start)
	d.start = end
	if name == "unembed" {
		d.f.Close()
	}
}
