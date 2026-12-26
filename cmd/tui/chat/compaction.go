package chat

import (
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
)

type Compaction struct {
	Summary string
	Stats   agent.CompactionStats
}

func (c Compaction) apply(m *chatModel) tea.Cmd {
	return m.transcript.compacted(m.layout, c, "Manual · /compact")
}

func (t *transcript) compacted(l layout, c Compaction, detail string) tea.Cmd {
	stats := c.Stats
	if stats.AfterTokens > 0 {
		t.tokens, t.estimated = stats.AfterTokens, true
	}
	label := ""
	if stats.BeforeTokens > 0 && stats.AfterTokens > 0 {
		before, after := tokenEstimate(stats.BeforeTokens), tokenEstimate(stats.AfterTokens)
		if before == after {
			before, after = formatInteger(stats.BeforeTokens), formatInteger(stats.AfterTokens)
		}
		label = fmt.Sprintf("~%s → ~%s tokens", before, after)
	}
	if stats.KeptTurns == 1 {
		detail += " · Last turn kept in full"
	} else if stats.KeptTurns > 1 {
		detail += fmt.Sprintf(" · Last %d turns kept in full", stats.KeptTurns)
	}
	entry := newChatEntry(chatEntry{
		role: "compaction_summary", content: agent.CompactionSummaryText(c.Summary), label: label, detail: detail,
	})
	t.entries = append(t.entries, entry)
	return t.printBlock(l, strings.Join(compactionPreview(entry, l.width), "\n")+"\n")
}

func tokenEstimate(tokens int) string {
	if tokens >= 1024 && tokens < 10*1024 {
		return fmt.Sprintf("%.2gK", float64(tokens)/1024)
	}
	return contextLabel(tokens)
}

func compactionHeading(entry chatEntry, width int, preview bool) string {
	title := chatMessageIndent + chatToolDoneStyle.Render("•") + " " + chatStrongStyle.Render("Context compacted")
	space := width - ansi.StringWidth(title)
	stats, hint := "", ""
	if preview && entry.content != "" && space >= len("  ctrl+o") {
		hint = "  ctrl+o"
		space -= len(hint)
	}
	if entry.label != "" && space >= 2+ansi.StringWidth(entry.label) {
		stats = "  " + entry.label
		space -= ansi.StringWidth(stats)
	}
	if hint != "" && space >= len(" to expand") {
		hint += " to expand"
	}
	return ansi.Truncate(title+chatMetaStyle.Render(stats+hint), width, "…")
}

func compactionPreview(entry chatEntry, width int) []string {
	lines := []string{compactionHeading(entry, width, true)}
	first, _, _ := strings.Cut(strings.TrimSpace(entry.content), "\n")
	if first != "" && width > 4 {
		first = strings.ReplaceAll(first, "\t", "    ")
		lines = append(lines, "    "+chatToolOutputStyle.Render(ansi.Truncate(first, width-4, "…")))
	}
	return lines
}
