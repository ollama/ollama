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

	chatMetaStyle = lipgloss.NewStyle().
			Faint(true)

	chatFooterStyle = lipgloss.NewStyle().
			Faint(true)

	chatInputBorderStyle = lipgloss.NewStyle().
				Faint(true)

	chatInputPlaceholderStyle = lipgloss.NewStyle().
					Foreground(lipgloss.Color("8"))

	chatCursorStyle = lipgloss.NewStyle().
			Reverse(true)

	chatBlankCursorStyle = lipgloss.NewStyle().
				Faint(true)

	chatUserStyle = lipgloss.NewStyle()

	chatUserBlockStyle = lipgloss.NewStyle().
				Foreground(lipgloss.AdaptiveColor{Light: "#777777", Dark: "#8a8a8a"})

	chatToolStyle = lipgloss.NewStyle()

	chatInlineCodeStyle = lipgloss.NewStyle().Foreground(lipgloss.CompleteAdaptiveColor{
		Light: lipgloss.CompleteColor{TrueColor: "#006879", ANSI256: "23", ANSI: chatAnsiCyan},
		Dark:  lipgloss.CompleteColor{TrueColor: "#78dce8", ANSI256: "116", ANSI: chatAnsiCyan},
	})

	chatShellWordStyle = lipgloss.NewStyle().Foreground(lipgloss.CompleteAdaptiveColor{
		Light: lipgloss.CompleteColor{TrueColor: "#196b42", ANSI256: "22", ANSI: chatAnsiGreen},
		Dark:  lipgloss.CompleteColor{TrueColor: "#95d5a4", ANSI256: "115", ANSI: chatAnsiGreen},
	})

	chatShellStringStyle = lipgloss.NewStyle().Foreground(lipgloss.CompleteAdaptiveColor{
		Light: lipgloss.CompleteColor{TrueColor: "#895500", ANSI256: "94", ANSI: chatAnsiYellow},
		Dark:  lipgloss.CompleteColor{TrueColor: "#edc779", ANSI256: "222", ANSI: chatAnsiYellow},
	})

	chatStrongStyle = lipgloss.NewStyle().
			Bold(true)

	chatLinkStyle = lipgloss.NewStyle().
			Underline(true).
			Foreground(lipgloss.Color(chatAnsiCyan))

	chatImageStyle = lipgloss.NewStyle().
			Faint(true)

	chatBlockquoteStyle = lipgloss.NewStyle().
				Faint(true)

	chatTableBorderStyle = lipgloss.NewStyle().
				Faint(true)

	chatToolRunningStyle = lipgloss.NewStyle().
				Foreground(lipgloss.Color(chatAnsiYellow))

	chatToolDoneStyle = lipgloss.NewStyle().
				Foreground(lipgloss.Color(chatAnsiGreen))

	chatToolMixedStyle = lipgloss.NewStyle().
				Foreground(lipgloss.Color("208"))

	chatToolOutputStyle = lipgloss.NewStyle().
				Foreground(lipgloss.AdaptiveColor{Light: "#666666", Dark: "#a0a0a0"})

	chatThinkingStyle = chatToolOutputStyle.Faint(true)

	chatDiffMetaStyle = lipgloss.NewStyle().
				Faint(true)

	chatDiffFileStyle = lipgloss.NewStyle().
				Bold(true).
				Foreground(lipgloss.Color(chatAnsiCyan))

	chatDiffHunkStyle = lipgloss.NewStyle().
				Foreground(lipgloss.Color(chatAnsiBlue))

	chatDiffAddStyle = lipgloss.NewStyle().
				Foreground(lipgloss.Color(chatAnsiGreen))

	chatDiffDeleteStyle = lipgloss.NewStyle().
				Foreground(lipgloss.Color(chatAnsiRed))

	chatErrorStyle = lipgloss.NewStyle().
			Foreground(lipgloss.Color(chatAnsiRed))

	chatFullAccessStyle = lipgloss.NewStyle().
				Foreground(lipgloss.AdaptiveColor{Light: "#906619", Dark: "#d6ae63"})

	chatCommandNameStyle = lipgloss.NewStyle()

	chatPickerTitleStyle = lipgloss.NewStyle().
				Bold(true)

	chatPickerSelectedStyle = lipgloss.NewStyle().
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
