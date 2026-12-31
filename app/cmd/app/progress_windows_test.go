//go:build windows

package main

import (
	"testing"
	"time"
)

func TestUpdateProgress(t *testing.T) {
	for _, dpi := range []uint32{96, 120, 144, 192} {
		var p updateProgress
		track := progressTrack(dpi)
		start, end := p.fill(track, 0), p.fill(track, time.Second)
		if start.Left != track.Left || end.Right != track.Right || start.Right >= end.Left || p.fill(track, 2*time.Second) != start {
			t.Fatalf("sweep at %d DPI: %v to %v in %v", dpi, start, end, track)
		}

		if !p.advance(500) {
			t.Fatal("ignored first progress report")
		}
		for _, v := range []uintptr{0, 499, 500, 1001, ^uintptr(0)} {
			if p.advance(v) {
				t.Fatalf("accepted progress %d after 500", v)
			}
		}
		half := p.fill(track, 0)
		if half.Left != track.Left || half.Right != (track.Left+track.Right)/2 || p.fill(track, time.Second) != half {
			t.Fatalf("expected steady half bar at %d DPI, got %v in %v", dpi, half, track)
		}
		if !p.advance(1000) || p.fill(track, 0) != track {
			t.Fatalf("bar didn't fill at %d DPI", dpi)
		}
	}
}
