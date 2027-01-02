package tools

import (
	"bytes"
	"fmt"
	"sync"
)

type outputSize struct {
	bytes, lines int64
	openLine     bool
}

func (s *outputSize) add(p []byte) {
	if len(p) == 0 {
		return
	}
	s.bytes += int64(len(p))
	if s.openLine {
		s.lines--
	}
	s.lines += int64(bytes.Count(p, []byte{'\n'}))
	s.openLine = p[len(p)-1] != '\n'
	if s.openLine {
		s.lines++
	}
}

type shellLog struct {
	mu        sync.Mutex // stdout and stderr write concurrently
	outputs   *ShellOutputs
	threshold int
	prefix    []byte
	pending   *pendingLog
	emitted   outputSize
	saved     outputSize
}

// Spill only on overflow. A temp file error must never change the command's
// exit status or stop draining its pipes.
func (l *shellLog) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.pending == nil && l.emitted.bytes == 0 {
		if len(l.prefix)+len(p) <= l.threshold {
			l.prefix = append(l.prefix, p...)
			return len(p), nil
		}
		l.spill()
	}
	l.capture(p)
	return len(p), nil
}

func (l *shellLog) spill() {
	l.pending = l.outputs.start()
	l.capture(l.prefix)
	l.prefix = nil
}

func (l *shellLog) capture(p []byte) {
	if len(p) > 0 && l.pending != nil && l.saved.bytes == l.emitted.bytes {
		n := l.outputs.write(l.pending, p)
		l.saved.add(p[:n])
	}
	l.emitted.add(p)
}

type logSummary struct {
	path           string
	emitted, saved outputSize
}

// Called after the command and both output writers have stopped.
func (l *shellLog) finish() logSummary {
	info := logSummary{emitted: l.emitted, saved: l.saved}
	if l.pending != nil {
		info.path = l.outputs.finish(l.pending)
	}
	return info
}

func (s outputSize) String() string {
	return fmt.Sprintf("%d line%s, %d byte%s", s.lines, plural(int(s.lines)), s.bytes, plural(int(s.bytes)))
}

func (l logSummary) notice() string {
	if l.emitted.bytes == 0 {
		return ""
	}
	if l.path == "" {
		return fmt.Sprintf("[%s emitted, log unavailable]\n", l.emitted)
	}
	counts := l.emitted.String()
	if l.emitted.bytes != l.saved.bytes {
		counts = "Partial log · " + counts + " emitted · first " + l.saved.String()
		if l.saved.openLine {
			counts += " (last line cut)"
		}
	}
	start := max(1, l.saved.lines/2)
	end := min(l.saved.lines, start+39)
	return fmt.Sprintf("[%s saved to %s]\n[read start=%d end=%d or %s]\n", counts, l.path, start, end, shellLogHint(start, end))
}
