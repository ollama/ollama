package inkling2

import (
	"fmt"
	"log/slog"
	"os"
	"runtime"
)

// PROBE: counts putConvStates deferrals by caller.
var zzDeferOn = os.Getenv("INK_DEFERPROBE") != ""
var zzDefer = map[string]int{}
var zzDeferN int

func zzDeferCount(deferred, wrapped bool) {
	if !zzDeferOn {
		return
	}
	_, file, line, _ := runtime.Caller(2)
	zzDefer[fmt.Sprintf("%s:%d deferred=%v wrapped=%v", file[len(file)-20:], line, deferred, wrapped)]++
	zzDeferN++
	if zzDeferN%20000 == 0 {
		slog.Info("zz defer", "counts", fmt.Sprint(zzDefer))
	}
}
