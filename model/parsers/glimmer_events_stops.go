package parsers

import "strings"

// Break ties at the same byte position in request order. SetStops has
// already removed empty strings.
func glimmerStopIndex(text string, stops []string) int {
	cut := -1
	for _, stop := range stops {
		if i := strings.Index(text, stop); i >= 0 && (cut < 0 || i < cut) {
			cut = i
		}
	}
	return cut
}

// Plain streaming applies request stops to parsed content deltas. A held
// suffix can span intervening reasoning and is released at successful EOF.
func (p *GlimmerParser) cutContent(text string) string {
	text = p.pendingContent + text
	p.pendingContent = ""
	if i := glimmerStopIndex(text, p.stops); i >= 0 {
		p.cut, p.requestCut = true, true
		return text[:i]
	}
	end := len(text)
	for _, stop := range p.stops {
		for i := max(0, len(text)-len(stop)+1); i < end; i++ {
			if strings.HasPrefix(stop, text[i:]) {
				end = i
				break
			}
		}
	}
	p.pendingContent = text[end:]
	return text[:end]
}

// Tool turns and buffered answers match on the raw visible body spans,
// before removing ATEM calls. This includes non-private parameter values,
// but excludes headers and matches crossing a removed control token.
func (p *GlimmerParser) captureRaw(chunk string, nativeSuffix int) {
	old := p.raw.Len()
	p.raw.WriteString(chunk)
	p.rawEnd = p.raw.Len()
	if p.cut {
		p.rawEnd -= nativeSuffix
	}
	// Only a match in or overlapping the new chunk can be new. Avoid a
	// framing pass unless there is a candidate request string.
	start := old
	for _, s := range p.stops {
		start = min(start, old-len(s)+1)
	}
	start = max(start, len(p.preamble))
	if len(p.stops) == 0 || glimmerStopIndex(p.raw.String()[start:], p.stops) < 0 {
		return
	}
	t := glimmerScanTurn(p.raw.String())
	t.bodies(func(self bool, a, b int) {
		if self || b <= start || a > p.rawEnd || p.requestCut {
			return
		}
		t.bodySpans(a, b, func(lo, hi int) {
			lo = max(lo, start)
			if lo >= hi || p.requestCut {
				return
			}
			if i := glimmerStopIndex(t.raw[lo:hi], p.stops); i >= 0 && lo+i <= p.rawEnd {
				p.cut, p.requestCut = true, true
				p.rawEnd = lo + i
			}
		})
	})
}
