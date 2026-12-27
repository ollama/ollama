package metrics

import (
	"bytes"
	"cmp"
	"fmt"
	"maps"
	"net/http"
	"slices"
)

type httpKey struct {
	action string
	status int
}

// CountHTTP counts a finished HTTP request. The action must come from a fixed
// set, such as the routes of the server, and not from the client.
func (m *Metrics) CountHTTP(action string, status int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.http == nil {
		m.http = make(map[httpKey]uint64)
	}
	m.http[httpKey{action, status}]++
}

func (m *Metrics) writeHTTP(b *bytes.Buffer) {
	m.mu.Lock()
	counts := maps.Clone(m.http)
	m.mu.Unlock()

	b.WriteString("# HELP http_requests_total HTTP requests by action. The action \"all\" counts every request.\n# TYPE http_requests_total counter\n")
	for _, k := range slices.SortedFunc(maps.Keys(counts), func(a, b httpKey) int {
		return cmp.Or(cmp.Compare(a.action, b.action), cmp.Compare(a.status, b.status))
	}) {
		fmt.Fprintf(b, "http_requests_total{action=%q,status=%q,status_code=\"%d\"} %d\n", k.action, http.StatusText(k.status), k.status, counts[k])
	}
}
