//go:build windows || darwin || linux

package ui

import (
	"encoding/json"
	"log/slog"
	"strconv"
	"sync"
)

// eventLogSize is how many recent events a page that falls behind can catch
// up on.
const eventLogSize = 4096

// Event is one event, encoded as the JSON object the page receives.
type Event struct {
	Seq  uint64
	JSON json.RawMessage
}

// Events is the ordered list of everything Go tells the page. Every event
// has a seq, so the page can tell which events a snapshot already holds.
type Events struct {
	mu   sync.Mutex
	seq  uint64
	log  []Event
	subs map[chan Event]struct{}
}

// Emit adds an event. fields must encode as a JSON object; its keys are sent
// alongside seq and type.
func (e *Events) Emit(typ string, fields any) uint64 {
	body, err := json.Marshal(fields)
	if err != nil || len(body) < 2 || body[0] != '{' {
		slog.Error("invalid event", "type", typ, "error", err)
		body = []byte("{}")
	}
	name, _ := json.Marshal(typ)

	e.mu.Lock()
	defer e.mu.Unlock()
	e.seq++
	data := []byte(`{"seq":` + strconv.FormatUint(e.seq, 10) + `,"type":` + string(name))
	if len(body) > 2 {
		data = append(append(data, ','), body[1:]...)
	} else {
		data = append(data, '}')
	}
	event := Event{Seq: e.seq, JSON: data}

	e.log = append(e.log, event)
	if len(e.log) > 2*eventLogSize {
		e.log = append([]Event(nil), e.log[len(e.log)-eventLogSize:]...)
	}
	for ch := range e.subs {
		select {
		case ch <- event:
		default:
			// The subscriber fell behind. It subscribes again with its last seq.
			close(ch)
			delete(e.subs, ch)
		}
	}
	return e.seq
}

// Seq returns the seq of the latest event.
func (e *Events) Seq() uint64 {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.seq
}

// Subscribe returns the logged events after seq and a channel of new ones.
// The channel closes if the subscriber falls too far behind. Call cancel to
// stop receiving.
func (e *Events) Subscribe(after uint64) (missed []Event, events <-chan Event, cancel func()) {
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, event := range e.log {
		if event.Seq > after {
			missed = append(missed, event)
		}
	}

	ch := make(chan Event, 1024)
	if e.subs == nil {
		e.subs = make(map[chan Event]struct{})
	}
	e.subs[ch] = struct{}{}
	return missed, ch, func() {
		e.mu.Lock()
		defer e.mu.Unlock()
		if _, ok := e.subs[ch]; ok {
			delete(e.subs, ch)
			close(ch)
		}
	}
}

// Pump sends every event to send, in order, for as long as the app runs. A
// subscriber that falls behind picks up again after the last event it sent.
func (e *Events) Pump(send func(json.RawMessage)) {
	after := e.Seq()
	for {
		missed, events, cancel := e.Subscribe(after)
		for _, ev := range missed {
			send(ev.JSON)
			after = ev.Seq
		}
		for ev := range events {
			send(ev.JSON)
			after = ev.Seq
		}
		cancel()
	}
}
