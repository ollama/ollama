package chat

import (
	"cmp"
	"fmt"
	"slices"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/cmd/tui"
)

type layout struct {
	width, height int
}

// Reserve the last column to avoid terminal auto-wrap at the right edge.
func newLayout(width, height int) layout {
	return layout{width: max(12, width-1), height: max(5, height)}
}

func (l layout) contentRows(boxHeight int) int { return max(0, l.height-boxHeight-1) }

func (m *chatModel) View() string {
	return inlineStart + m.view()
}

func (m *chatModel) view() string {
	l := m.layout
	if picker := m.overlay.picker; picker != nil {
		return picker.RenderCompactContent(max(2, min(9, l.height-6)))
	}
	if p := m.transcript.page; p != nil {
		return p.render(l)
	}
	if v := m.transcript.toolView; v != nil {
		return v.view(l)
	}
	approving := m.overlay.approval != nil
	running := m.turn != nil
	box := m.composer.box(l, approving)
	available := l.contentRows(len(box))
	var lines []string
	notice := m.notice
	switch {
	case approving:
		if available < 5 {
			return strings.Join(m.overlay.approval.lines(l.width, l.height), "\n")
		}
		lines = m.overlay.approval.lines(l.width, available)
		notice = ""
	case m.transcript.history != nil:
		lines = m.transcript.visibleLines(l.width, available)
		notice = ""
	case running:
		page, controls := m.liveViewport(len(box))
		lines = m.transcript.visibleLines(l.width, page)
		if len(controls) == 0 && len(lines) > 0 && len(lines) < page {
			lines = append(lines, "")
		}
		if m.transcript.live.screen == livePreview && len(lines) < page {
			recent := m.transcript.recent
			recent = recent[max(0, len(recent)-(page-len(lines))):]
			lines = append(slices.Clip(recent), lines...)
		}
		lines = append(lines, controls...)
		notice = ""
	default:
		lines = m.composer.completionLines(m.state, l)
	}
	if notice != "" {
		lines = append(lines, chatMetaStyle.Render(ansi.Truncate(tui.TerminalText(notice), l.width, "…")))
	}
	lines = lines[max(0, len(lines)-available):]
	lines = append(lines, box...)
	lines = append(lines, l.footer(m.state, &m.transcript, running, approving))
	return strings.Join(lines, "\n")
}

// Scrolling and rendering share the rows left above the live controls.
func (m *chatModel) liveViewport(boxHeight int) (int, []string) {
	l := m.layout
	available := l.contentRows(boxHeight)
	suggestions := renderCompletions(m.composer.slashCompletions(m.state), m.composer.complete, l.width, max(1, available-2))
	var controls []string
	if live := &m.transcript.live; len(suggestions) < available {
		if live.activity != nil && live.activity.elapsed > 0 {
			controls = append(controls, live.activity.line(l.width))
		} else if live.status != "" {
			controls = append(controls, chatMetaStyle.Render(ansi.Truncate(tui.TerminalText(live.status), l.width, "…")))
		}
	}
	controls = append(controls, suggestions...)
	if m.notice != "" {
		controls = append(controls, chatMetaStyle.Render(ansi.Truncate(tui.TerminalText(m.notice), l.width, "…")))
	}
	controls = controls[max(0, len(controls)-available):]
	return available - len(controls), controls
}

func contextLabel(tokens int) string {
	switch {
	case tokens >= 1<<20:
		return fmt.Sprintf("%.3gM", float64(tokens)/(1<<20))
	case tokens >= 1024:
		return fmt.Sprintf("%dK", tokens/1024)
	default:
		return fmt.Sprint(tokens)
	}
}

func (l layout) footer(s State, t *transcript, running, approving bool) string {
	width := l.width
	footer := tui.TerminalText(cmp.Or(s.ModelLabel, s.Model))
	mode := ""
	if s.Permissions != nil {
		mode = s.Permissions.EffectiveMode(s.Reviewer != "").String()
		if s.ReviewerPending && !approving && s.Permissions.Mode() == agent.ApprovalModeAuto {
			mode = "auto"
		}
		footer += "  ·  " + mode
	}
	context := ""
	if s.Context > 0 {
		percent := 100 * t.tokens / s.Context
		usage := fmt.Sprintf("%d%%", percent)
		if t.estimated {
			usage = "~" + usage
			if percent == 0 {
				usage = "<1%"
			}
		}
		context = fmt.Sprintf("  ·  %s of %s", usage, contextLabel(s.Context))
	}
	hint := "shift+tab permissions"
	if mode == "" {
		hint = "/ for commands"
	}
	if running {
		hint = "esc stop"
		if t.live.screen == liveReader && lipgloss.Width(footer+context)+32 < width {
			hint = "pgup/pgdn scroll   esc stop"
		}
	}
	if approving {
		hint = ""
	}
	sameReviewer := s.ModelLabel != "" && strings.EqualFold(s.Reviewer, s.Model)
	if mode == "auto" && s.Reviewer != "" && !sameReviewer {
		reviewer := " (" + tui.TerminalText(s.Reviewer) + ")"
		if lipgloss.Width(footer+reviewer+context) <= width {
			footer += reviewer
		}
	}
	footer += context
	if t.history != nil {
		hint = "pgup/pgdn scroll   ctrl+o tools   esc close"
	}
	if running && lipgloss.Width(footer)+len(hint)+3 > width {
		hint = "esc stop"
		footer = strings.ReplaceAll(footer, "  ·  ", " · ")
	}
	const metricsSeparator = "  ·  "
	spaceForMetrics := width - lipgloss.Width(footer+metricsSeparator)
	if hint != "" {
		spaceForMetrics -= len(hint) + 2
	}
	if metrics := t.turnMetricsStatus(spaceForMetrics); metrics != "" {
		footer += metricsSeparator + metrics
	}
	if space := width - lipgloss.Width(footer) - len(hint); hint != "" && space >= 2 {
		footer += strings.Repeat(" ", space) + hint
	}
	footerStyle := chatFooterStyle
	if mode == "full" {
		footerStyle = chatFullAccessStyle
	}
	return footerStyle.Render(ansi.Truncate(tui.TerminalText(footer), width, "…"))
}
