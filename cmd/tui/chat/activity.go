package chat

import (
	"time"

	tea "github.com/charmbracelet/bubbletea"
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

// turnTick keeps the status line moving for the whole turn, tools included.
type turnTick struct {
	turn *turn
	at   time.Time
}

func (t *turn) tick() tea.Cmd {
	return tea.Tick(activityInterval, func(at time.Time) tea.Msg { return turnTick{t, at} })
}

func (a *modelActivity) tick(delay time.Duration) tea.Cmd {
	return tea.Tick(delay, func(at time.Time) tea.Msg { return activityTick{a, at} })
}
