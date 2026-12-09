package mlxrunner

// PROBE (not for upstream): INK_FIXKEEP=k verifies k drafts a single-lane
// round; INK_QLOG=path logs each round's drafted probabilities and the
// tokens it emitted.

import (
	"fmt"
	"os"
	"strconv"

	sampler "github.com/ollama/ollama/mlxrunner/sample"
)

var probeFixKeep, _ = strconv.Atoi(os.Getenv("INK_FIXKEEP"))

var zzQLog = func() *os.File {
	p := os.Getenv("INK_QLOG")
	if p == "" {
		return nil
	}
	f, _ := os.Create(p)
	return f
}()

func zzQLogProbs(c *draftCandidates) []float32 {
	if zzQLog == nil || c == nil || c.dist.IDs == nil {
		return nil
	}
	return chosenProbs(c)
}

func zzQLogRound(q []float32, results []sampler.Result) {
	if zzQLog == nil || q == nil || len(results) == 0 {
		return
	}
	s := ""
	for _, v := range q {
		s += fmt.Sprintf("%.5f ", v)
	}
	fmt.Fprintf(zzQLog, "%s| %d\n", s, len(results)-1)
}
