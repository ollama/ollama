package mlxrunner

// PROBE: INK_CPUPROF=path writes a CPU profile of the first 90 decode
// rounds that batch at least three requests.

import (
	"fmt"
	"log/slog"
	"os"
	"runtime"
	"runtime/pprof"
	"strconv"
)

var probeNoEarlyState = os.Getenv("INK_NOEARLYSTATE") != ""
var probeNoCut, _ = strconv.Atoi(os.Getenv("INK_NOCUT"))
var probeNoDecodeClear = os.Getenv("INK_NODECODECLEAR") != ""
var probeNoPrefetch = os.Getenv("INK_NOPREFETCH") != ""
var probeNoPrefetch1 = os.Getenv("INK_NOPREFETCH1") != "" // PROBE
var probeNoAsyncChunk = os.Getenv("INK_NOASYNCCHUNK") != "" // PROBE
var probeNoTailSubmit = os.Getenv("INK_NOTAILSUBMIT") != ""
var probeRotatePrefill = os.Getenv("INK_ROTATEPREFILL") != ""

var (
	probeCPUProfPath = os.Getenv("INK_CPUPROF")
	probeCPUProfFile *os.File
	probeCPUProfN    int
)

func probeCPUProfRound(lanes int) {
	if probeCPUProfPath == "" || lanes < 3 || probeCPUProfN > 90 {
		return
	}
	if probeCPUProfN == 0 {
		f, err := os.Create(probeCPUProfPath)
		if err != nil {
			slog.Info("cpuprof", "err", err)
			probeCPUProfN = 1000
			return
		}
		probeCPUProfFile = f
		pprof.StartCPUProfile(f)
	}
	probeCPUProfN++
	if probeCPUProfN > 90 {
		pprof.StopCPUProfile()
		probeCPUProfFile.Close()
		slog.Info("cpuprof written", "path", probeCPUProfPath)
	}
}

// PROBE: INK_TAILPROF=dir profiles each joint prefill of at most 16 rows a
// request into dir/tail_N.prof at 4 kHz.
var probeTailProfDir = os.Getenv("INK_TAILPROF")
var probeTailProfN int

func probeTailProfStart(width int) func() {
	if probeTailProfDir == "" || width > 16 {
		return func() {}
	}
	probeTailProfN++
	f, err := os.Create(fmt.Sprintf("%s/tail_%d.prof", probeTailProfDir, probeTailProfN))
	if err != nil {
		return func() {}
	}
	runtime.SetCPUProfileRate(4000)
	pprof.StartCPUProfile(f)
	return func() { pprof.StopCPUProfile(); f.Close() }
}
