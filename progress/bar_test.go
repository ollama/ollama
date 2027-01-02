package progress

import (
	"testing"
	"testing/synctest"
	"time"
)

func TestBarRate(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		b := NewBar("download", 5000, 1000)
		checkRate := func(want float64) {
			t.Helper()
			b.mu.Lock()
			defer b.mu.Unlock()
			if got := b.rate(); got != want {
				t.Errorf("rate at %d bytes = %v, want %v bytes/s", b.currentValue, got, want)
			}
		}

		time.Sleep(250 * time.Millisecond)
		b.Set(1250)
		checkRate(1000)

		time.Sleep(1250 * time.Millisecond)
		b.Set(2500)
		checkRate(1000)

		time.Sleep(time.Second)
		b.Set(5000)
		checkRate(1600)
	})
}
