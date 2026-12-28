package chat

import (
	"fmt"
	"time"

	"github.com/ollama/ollama/agent"
)

// tally estimates how many tokens the model has written in the step in progress.
// The shown count trails a little, so it climbs smoothly.
type tally struct{ runes, shown int }

func (t *tally) roll() {
	if to := agent.ApproximateTokens(t.runes); to > t.shown {
		t.shown += (to - t.shown + 11) / 12
	}
}

func tookText(took time.Duration) string {
	seconds := max(1, int(took.Seconds()))
	switch {
	case seconds < 60:
		return fmt.Sprintf("%ds", seconds)
	case seconds < 3600:
		return fmt.Sprintf("%dm %ds", seconds/60, seconds%60)
	}
	return fmt.Sprintf("%dh %dm", seconds/3600, seconds/60%60)
}
