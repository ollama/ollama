package sample

// ShortListK is the two-stage head safety gate: every draw shape that needs
// more than the short-list window (dense sampling, penalties, logprobs, a
// top-k above 64) must read 0, greedy reads 1, and the largest per-slot
// value wins across slots.

import (
	"testing"

	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestShortListK(t *testing.T) {
	mlxtest.SkipIfUnavailable(t)
	cases := []struct {
		name string
		opts []Options
		want int
	}{
		{"greedy reads one logit", []Options{{Temperature: 0}}, 1},
		{"greedy ignores top-k", []Options{{Temperature: 0, TopK: 40}}, 1},
		{"sampled top-k", []Options{{Temperature: 1, TopK: 40}}, 40},
		{"top-k at the window edge", []Options{{Temperature: 1, TopK: 64}}, 64},
		{"dense sampling", []Options{{Temperature: 1}}, 0},
		{"top-k above the window", []Options{{Temperature: 1, TopK: 65}}, 0},
		{"repeat penalty", []Options{{Temperature: 1, TopK: 40, RepeatLastN: 64, RepeatPenalty: 1.1}}, 0},
		{"presence penalty", []Options{{Temperature: 1, TopK: 40, RepeatLastN: 64, PresencePenalty: 0.5}}, 0},
		{"frequency penalty", []Options{{Temperature: 1, TopK: 40, RepeatLastN: 64, FrequencyPenalty: 0.5}}, 0},
		{"repeat last n zero disables the ring", []Options{{Temperature: 1, TopK: 40, RepeatLastN: 0, RepeatPenalty: 1.1}}, 40},
		{"logprobs", []Options{{Temperature: 1, TopK: 40, Logprobs: true}}, 0},
		{"top logprobs", []Options{{Temperature: 1, TopK: 40, TopLogprobs: 5}}, 0},
		{"largest of the slots", []Options{{Temperature: 1, TopK: 40}, {Temperature: 1, TopK: 20}}, 40},
		{"any dense slot disables", []Options{{Temperature: 1, TopK: 40}, {Temperature: 1}}, 0},
		{"any penalty slot disables", []Options{{Temperature: 1, TopK: 40}, {Temperature: 1, TopK: 20, RepeatLastN: 64, RepeatPenalty: 1.1}}, 0},
		{"greedy slots stay at one", []Options{{Temperature: 0}, {Temperature: 0, TopK: 40}}, 1},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				s := New(4096)
				defer s.Free()
				ids := make([]int, len(c.opts))
				for i, o := range c.opts {
					s.Add(i+1, o, nil)
					ids[i] = i + 1
				}
				if got := s.ShortListK(ids...); got != c.want {
					t.Fatalf("ShortListK = %d, want %d", got, c.want)
				}
			})
		})
	}
}
