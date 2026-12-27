package chat

import "github.com/charmbracelet/lipgloss"

const (
	chatAnsiRed         = "1"
	chatAnsiGreen       = "2"
	chatAnsiYellow      = "3"
	chatAnsiBlue        = "4"
	chatAnsiCyan        = "6"
	chatAnsiBrightBlack = "8"
)

var (
	chatHeaderStyle = lipgloss.NewStyle().
			Bold(true)

	chatMetaStyle = gray

	chatCursorStyle = lipgloss.NewStyle().
			Reverse(true)

	chatBlankCursorStyle = lipgloss.NewStyle()

	chatUserStyle = lipgloss.NewStyle()

	// Numbered blues are the same everywhere. ANSI blue is purple in Apple Terminal.
	chatInlineCodeStyle = lipgloss.NewStyle().
				Foreground(lipgloss.AdaptiveColor{Light: "25", Dark: "110"})

	chatLinkStyle = lipgloss.NewStyle().
			Underline(true)

	chatImageStyle = lipgloss.NewStyle().
			Faint(true)

	chatBlockquoteStyle = lipgloss.NewStyle().
				Faint(true)

	chatTableBorderStyle = lipgloss.NewStyle().
				Foreground(lipgloss.AdaptiveColor{Light: "250", Dark: "240"})

	chatPickerTitleStyle = lipgloss.NewStyle().
				Bold(true)

	chatPickerMetaStyle = lipgloss.NewStyle().
				Faint(true)

	chatHistoryTitleStyle = lipgloss.NewStyle().
				Bold(true)

	chatHistorySystemRoleStyle = lipgloss.NewStyle().
					Bold(true).
					Faint(true)

	chatHistoryUserRoleStyle = lipgloss.NewStyle().
					Bold(true).
					Foreground(lipgloss.Color(chatAnsiBlue))

	chatHistoryAssistantRoleStyle = lipgloss.NewStyle().
					Bold(true).
					Foreground(lipgloss.Color(chatAnsiYellow))

	chatHistoryToolRoleStyle = lipgloss.NewStyle().
					Bold(true).
					Foreground(lipgloss.Color(chatAnsiGreen))

	chatHistoryLabelStyle = lipgloss.NewStyle().
				Faint(true)

	chatHistoryTextStyle = lipgloss.NewStyle()
)
