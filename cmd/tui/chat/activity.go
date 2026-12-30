package chat

import (
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

const activityInterval = 80 * time.Millisecond

// One clock keeps the status line moving for the whole turn, tools included.
type turnTick struct{ turn *turn }

func (t *turn) tick() tea.Cmd {
	return tea.Tick(activityInterval, func(time.Time) tea.Msg { return turnTick{t} })
}
