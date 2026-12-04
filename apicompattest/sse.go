package apicompattest

import (
	"bufio"
	"bytes"
	"strings"
)

type event struct {
	Name string
	Data string
}

// parseSSE reports complete=false when the stream stops partway through an event.
func parseSSE(body []byte) (events []event, complete bool) {
	var name string
	var data []string
	pending := false

	scanner := bufio.NewScanner(bytes.NewReader(body))
	scanner.Buffer(make([]byte, 0, 64*1024), len(body)+1)
	for scanner.Scan() {
		line := strings.TrimSuffix(scanner.Text(), "\r")
		switch {
		case line == "":
			if pending {
				events = append(events, event{Name: name, Data: strings.Join(data, "\n")})
			}
			name, data, pending = "", nil, false
		case strings.HasPrefix(line, ":"):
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
