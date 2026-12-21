package chat

import (
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/cmd/launch"
)

const activityInterval = 80 * time.Millisecond

type modelActivity struct {
	started time.Time
	elapsed time.Duration
	runes   int
}

type activityTick struct {
	request *modelActivity
	at      time.Time
}

func (a *modelActivity) tick(delay time.Duration) tea.Cmd {
	return tea.Tick(delay, func(at time.Time) tea.Msg { return activityTick{a, at} })
}

func (a *modelActivity) line(width int, verifying bool) string {
	frame := launch.SpinnerFrames[int(a.elapsed/activityInterval)%len(launch.SpinnerFrames)]
	label := "Waiting for model…"
	if verifying {
		label = "Verifying…"
	} else if a.runes > 0 {
		label = "Thinking…"
	}
	title := frame + " " + label
	detail := "  <1s"
	if a.elapsed >= time.Second {
		detail = "  " + a.elapsed.Truncate(time.Second).String()
	}
	if n := agent.ApproximateTokens(a.runes); n > 0 {
		count := "  ·  ~" + formatInteger(n) + " token"
		if n != 1 {
			count += "s"
		}
		if ansi.StringWidth(title+detail+count) <= width {
			detail += count
		}
	}
	return ansi.Truncate(title+chatMetaStyle.Render(detail), width, "…")
}
