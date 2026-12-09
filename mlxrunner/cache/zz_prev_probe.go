package cache

import (
	"fmt"
	"log/slog"
	"os"
	"time"
)

// PROBE: why a batched Get could not reuse the last batched states.
var zzPrevOn = os.Getenv("INK_PREVPROBE") != ""
var zzPrev = map[string]int{}
var zzPrevN int

func zzPrevMiss(owner *RecurrentCache, b *batchedRecurrent, i int, group *recurrentGroup) {
	if !zzPrevOn {
		return
	}
	reason := "?"
	switch {
	case owner.batched == nil:
		reason = "no record"
	case owner.convState != owner.batched.convRef:
		reason = "conv replaced"
	case owner.deltaState != owner.batched.deltaRef:
		reason = "delta replaced"
	case b != nil && b.row != i:
		reason = fmt.Sprintf("row %d at %d", b.row, i)
	case b != nil:
		reason = "other group"
	}
	zzPrev[fmt.Sprintf("row%d dim%d %s", i, owner.convDim, reason)]++
	if zzPrevN++; zzPrevN%2000 == 0 {
		slog.Info("zz prev", "misses", fmt.Sprint(zzPrev))
	}
}

var zzResolveN int
var zzResolveSum time.Duration

// zzResolveTime logs the mean host time of resolveConvs (PROBE).
func zzResolveTime(d time.Duration, layers int) {
	if !zzPrevOn || layers == 0 {
		return
	}
	zzResolveSum += d
	if zzResolveN++; zzResolveN%500 == 0 {
		slog.Info("zz resolveConvs", "mean_us", zzResolveSum.Microseconds()/int64(zzResolveN), "layers", layers)
	}
}
