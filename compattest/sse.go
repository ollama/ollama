package compattest

import (
	"bufio"
	"bytes"
	"strings"
)

// event is one server-sent event.
type event struct {
	// Name is the event field, empty for data-only events.
	Name string
	Data string
}

// parseSSE splits a server-sent event stream into events. It reports whether
// the stream ended cleanly: a final event without its terminating blank line
// means the stream was cut off.
func parseSSE(body []byte) (events []event, complete bool) {
	var name string
	var data []string
	pending := false

	sc := bufio.NewScanner(bytes.NewReader(body))
	sc.Buffer(make([]byte, 0, 64*1024), len(body)+1)
	for sc.Scan() {
		line := strings.TrimSuffix(sc.Text(), "\r")
		switch {
		case line == "":
			if pending {
				events = append(events, event{Name: name, Data: strings.Join(data, "\n")})
			}
			name, data, pending = "", nil, false
		case strings.HasPrefix(line, ":"):
			// comment
		case strings.HasPrefix(line, "event:"):
			name = strings.TrimPrefix(strings.TrimPrefix(line, "event:"), " ")
			pending = true
		case strings.HasPrefix(line, "data:"):
			data = append(data, strings.TrimPrefix(strings.TrimPrefix(line, "data:"), " "))
			pending = true
		}
	}
	return events, !pending
}
