package cache

// PROBE: INK_DONATION=1 reports how often an ordered append wrote in place.

import (
	"log/slog"
	"os"

	"github.com/ollama/ollama/mlx"
)

var zzDonationOn = os.Getenv("INK_DONATION") != ""
var zzSame, zzMoved int

// zzDonation compares keys' buffer with the one the previous append wrote
// into, then records the buffer the next append will check.
func zzDonation(prev *uintptr, keys *mlx.Array) {
	if !zzDonationOn || keys == nil {
		return
	}
	p := keys.ZZPtr()
	if p == 0 {
		*prev = 0
		return
	}
	if *prev != 0 {
		if p == *prev {
			zzSame++
		} else {
			zzMoved++
		}
		if (zzSame+zzMoved)%20000 == 0 {
			slog.Info("zz donation", "same", zzSame, "moved", zzMoved)
		}
	}
	*prev = p
}

var zzStubKV = os.Getenv("INK_STUB_KV") != "" // PROBE
