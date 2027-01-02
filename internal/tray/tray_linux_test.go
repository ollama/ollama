//go:build linux

package tray

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestRetry(t *testing.T) {
	missing := errors.New("no host")

	calls := 0
	err := retry(t.Context(), time.Minute, time.Millisecond, func() error {
		if calls++; calls < 3 {
			return missing
		}
		return nil
	})
	if err != nil || calls != 3 {
		t.Errorf("late host: err = %v after %d calls", err, calls)
	}

	never := func() error { return missing }
	if err := retry(t.Context(), 10*time.Millisecond, time.Millisecond, never); !errors.Is(err, missing) {
		t.Errorf("no host: err = %v", err)
	}

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := retry(ctx, time.Minute, time.Minute, never); !errors.Is(err, missing) {
		t.Errorf("canceled: err = %v", err)
	}
}
