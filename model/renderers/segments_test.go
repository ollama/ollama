package renderers

import (
	"slices"
	"testing"
)

func TestSegmentBuilder(t *testing.T) {
	var b segmentBuilder
	b.content("") // empty writes add nothing
	b.control("<s>")
	b.control("[INST]")
	b.content("say ")
	b.content("[/INST]")
	b.control("")
	b.control("[/INST]")
	want := []Segment{{Text: "<s>[INST]"}, {Text: "say [/INST]", Content: true}, {Text: "[/INST]"}}
	if got := b.Segments(); !slices.Equal(got, want) {
		t.Fatalf("Segments() = %+v, want %+v", got, want)
	}
	b.content("more")
	want = append(want, Segment{Text: "more", Content: true})
	if got := b.Segments(); !slices.Equal(got, want) {
		t.Fatalf("Segments() after more writes = %+v, want %+v", got, want)
	}
	if got := JoinSegments(want); got != "<s>[INST]say [/INST][/INST]more" {
		t.Fatalf("JoinSegments = %q", got)
	}
}

// Renderers without segments render as before.
func TestRenderSegmentsWithRendererUnsupported(t *testing.T) {
	segments, err := RenderSegmentsWithRenderer("lfm3", nil, nil, nil)
	if err != nil || segments != nil {
		t.Fatalf("segments %+v, error %v; want neither", segments, err)
	}
	if segments, err := RenderSegmentsWithRenderer("no-such-renderer", nil, nil, nil); err != nil || segments != nil {
		t.Fatalf("unknown renderer: segments %+v, error %v", segments, err)
	}
}
