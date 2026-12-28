package chat

import (
	"bytes"
	"context"
	"math"
	"runtime"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/lucasb-eyer/go-colorful"
	"github.com/muesli/termenv"
)

// A terminal can turn dark or light while a conversation is open. Its colors are
// asked for again when it gets focus, when it says it changed, and when the Mac
// did. Asking all the time would mark a tab in the background as busy.
const (
	askColors   = "\x1b]10;?\x1b\\\x1b]11;?\x1b\\"
	themeDark   = "\x1b[?997;1n" // what a terminal reports, if it can
	themeLight  = "\x1b[?997;2n"
	lookEvery   = 2 * time.Second // at the Mac's setting
	colorsEvery = 500 * time.Millisecond
	themeTakes  = 3 * time.Second // for the terminal to follow the Mac
	answerTakes = 500 * time.Millisecond
)

var (
	band     lipgloss.TerminalColor = lipgloss.AdaptiveColor{Light: "255", Dark: "235"}
	bandText lipgloss.TerminalColor = lipgloss.NoColor{}
)

type terminalColors struct {
	back, text colorful.Color
	named      bool // the terminal said what color its text is
}

func (c terminalColors) dark() bool {
	return 0.299*c.back.R+0.587*c.back.G+0.114*c.back.B <= 0.5
}

// use makes the band a step away from the terminal's own background, so it shows
// on any theme. The words on it name their color too, or they would vanish from
// the bands already printed when the terminal changes.
func (c terminalColors) use() {
	to, amount := 0.0, 0.05
	if c.dark() {
		to, amount = 1, 0.13
	}
	mix := c.back
	mix.R, mix.G, mix.B = mix.R+(to-mix.R)*amount, mix.G+(to-mix.G)*amount, mix.B+(to-mix.B)*amount
	if lipgloss.ColorProfile() == termenv.TrueColor {
		band = lipgloss.Color(mix.Hex())
	} else {
		gray := math.Round(((mix.R+mix.G+mix.B)/3*255 - 8) / 10)
		band = lipgloss.Color(strconv.Itoa(232 + clamp(int(gray), 0, 23)))
	}
	bandText = lipgloss.NoColor{}
	if c.named {
		bandText = lipgloss.Color(c.text.Hex())
	}
	lipgloss.SetHasDarkBackground(c.dark())
	clear(codeCache)
}

// readColors asks before Bubble Tea starts reading the terminal.
func readColors() (c terminalColors) {
	out := lipgloss.DefaultRenderer().Output()
	back, ok := out.BackgroundColor().(termenv.RGBColor)
	if !ok {
		return c
	}
	c.back = termenv.ConvertToRGB(back)
	if text, ok := out.ForegroundColor().(termenv.RGBColor); ok {
		c.text, c.named = termenv.ConvertToRGB(text), true
	}
	c.use()
	return c
}

// watching is what decides when to ask for the colors.
type watching struct {
	leaving bool // something else is about to read the terminal
	changed time.Time
}

// themeMsg comes when the Mac or the terminal turned dark or light.
type (
	themeMsg  struct{}
	colorTick struct{}
)

// watchTheme looks at the Mac's own setting, which costs the terminal nothing.
func watchTheme(ctx context.Context, changed func()) {
	if runtime.GOOS != "darwin" {
		return
	}
	for dark := systemDark(); ctx.Err() == nil; time.Sleep(lookEvery) {
		if now := systemDark(); now != dark {
			dark = now
			changed()
		}
	}
}

// followTheme asks again for a while, because the terminal can follow the Mac a
// little later.
func (m *chatModel) followTheme() tea.Cmd {
	m.askForColors()
	if time.Since(m.watching.changed) > themeTakes {
		return nil
	}
	return tea.Tick(colorsEvery, func(time.Time) tea.Msg { return colorTick{} })
}

func (m *chatModel) askForColors() {
	if m.input == nil || !m.screen.focus || m.watching.leaving || m.input.colorAnswers.waiting() {
		return
	}
	m.input.asked.Store(time.Now().UnixNano())
	m.transcript.steps = append(m.transcript.steps, step{mode: askColors})
}

// leave lets the last answer arrive first, or it would be typed into whatever
// reads the terminal next.
func (m *chatModel) leave(next tea.Cmd) tea.Cmd {
	m.watching.leaving = true
	if !m.input.waiting() {
		return next
	}
	return tea.Sequence(func() tea.Msg {
		for m.input.waiting() {
			time.Sleep(5 * time.Millisecond)
		}
		return nil
	}, next)
}

func (m *chatModel) recolor(c terminalColors) {
	if c != m.colors {
		m.colors = c
		c.use()
		m.transcript.recolor()
	}
}

// colorAnswers takes the terminal's answers about its colors out of what is typed.
type colorAnswers struct {
	send   func(tea.Msg)
	colors terminalColors
	sent   terminalColors
	asked  atomic.Int64 // when, until the answer is here
}

func (t *colorAnswers) waiting() bool {
	return recent(t.asked.Load())
}

// recent reports whether an answer asked for then can still come.
func recent(asked int64) bool {
	return asked != 0 && time.Since(time.Unix(0, asked)) < answerTakes
}

// take reads an answer from the start of buf. More of it can still be on its way.
func (t *colorAnswers) take(buf []byte) (n int, more bool) {
	const start = "\x1b]1"
	if len(buf) < len(start) {
		return 0, len(buf) > 1 && t.waiting() && strings.HasPrefix(start, string(buf))
	}
	if !bytes.HasPrefix(buf, []byte(start)) {
		return 0, false
	}
	end := bytes.IndexAny(buf, "\a\\")
	if end < 0 {
		return 0, len(buf) < 64
	}
	t.answer(string(buf[:end+1]))
	return end + 1, false
}

func (t *colorAnswers) answer(s string) {
	s = strings.TrimRight(s, "\a\x1b\\")
	if c, ok := parseColor(strings.TrimPrefix(s, "\x1b]10;")); ok {
		t.colors.text, t.colors.named = c, true
	} else if c, ok := parseColor(strings.TrimPrefix(s, "\x1b]11;")); ok {
		t.asked.Store(0)
		if t.colors.back = c; t.colors != t.sent {
			t.sent = t.colors
			go t.send(t.colors) // The program may be waiting for this read.
		}
	}
}

// parseColor reads rgb:ffff/ffff/ffff, or fewer digits.
func parseColor(s string) (c colorful.Color, ok bool) {
	parts := strings.Split(strings.TrimPrefix(s, "rgb:"), "/")
	if !strings.HasPrefix(s, "rgb:") || len(parts) != 3 {
		return c, false
	}
	for i, to := range []*float64{&c.R, &c.G, &c.B} {
		v, err := strconv.ParseUint(parts[i], 16, 16)
		if err != nil {
			return c, false
		}
		*to = float64(v) / float64(uint64(1)<<(4*len(parts[i]))-1)
	}
	return c, true
}
