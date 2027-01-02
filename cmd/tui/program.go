package tui

import (
	"os"
	"sync"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/muesli/termenv"

	"github.com/ollama/ollama/cmd/tui/termquery"
)

// Bubble Tea is initialized by now.
func init() { termquery.Restore() }

// DetectBackground asks the terminal for its background color, once. Call it
// before a program starts, which would otherwise take the terminal's answer.
var DetectBackground = sync.OnceFunc(func() {
	lipgloss.SetHasDarkBackground(termenv.NewOutput(os.Stdout).HasDarkBackground())
})

func newProgram(model tea.Model, opts ...tea.ProgramOption) *tea.Program {
	DetectBackground()
	return tea.NewProgram(model, opts...)
}
