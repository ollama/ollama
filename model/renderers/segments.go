package renderers

import (
	"strings"

	"github.com/ollama/ollama/api"
)

// Segment is a piece of a rendered prompt: message text (Content) or
// template markup.
type Segment struct {
	Text    string
	Content bool
}

// SegmentRenderer is implemented by renderers that mark message content.
// RenderSegments must join to what Render returns.
type SegmentRenderer interface {
	RenderSegments(messages []api.Message, tools []api.Tool, think *api.ThinkValue) ([]Segment, error)
}

// RenderSegmentsWithRenderer returns nil for a renderer that doesn't
// implement SegmentRenderer.
func RenderSegmentsWithRenderer(name string, msgs []api.Message, tools []api.Tool, think *api.ThinkValue) ([]Segment, error) {
	sr, ok := rendererForName(name).(SegmentRenderer)
	if !ok {
		return nil, nil
	}
	return sr.RenderSegments(msgs, tools, think)
}

// JoinSegments concatenates segments into the flat prompt.
func JoinSegments(segments []Segment) string {
	var sb strings.Builder
	for _, s := range segments {
		sb.WriteString(s.Text)
	}
	return sb.String()
}

// segmentBuilder builds segments, merging adjacent writes of one kind.
type segmentBuilder struct {
	segments  []Segment
	cur       strings.Builder
	inContent bool // the kind of cur
}

func (b *segmentBuilder) write(text string, content bool) {
	if text == "" {
		return
	}
	if content != b.inContent {
		b.flush()
		b.inContent = content
	}
	b.cur.WriteString(text)
}

func (b *segmentBuilder) flush() {
	if b.cur.Len() > 0 {
		b.segments = append(b.segments, Segment{Text: b.cur.String(), Content: b.inContent})
		b.cur.Reset()
	}
}

// control appends template markup.
func (b *segmentBuilder) control(text string) { b.write(text, false) }

// content appends message text.
func (b *segmentBuilder) content(text string) { b.write(text, true) }

// Segments returns the segments written so far.
func (b *segmentBuilder) Segments() []Segment {
	b.flush()
	return b.segments
}
