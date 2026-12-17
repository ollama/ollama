//go:build harmonyos && harmony_ark

package llm

import (
	"crypto/sha256"
	"encoding/binary"
	"strings"
	"sync"
	"unicode"

	"github.com/ollama/ollama/api"
)

const (
	x90ThinkOpenTag  = "<think>"
	x90ThinkCloseTag = "</think>"
)

func x90Effort(think *api.ThinkValue) string {
	if think == nil || think.Value == nil {
		return "off"
	}
	switch v := think.Value.(type) {
	case bool:
		if v {
			return "high"
		}
		return "off"
	case string:
		switch v {
		case "low", "high", "xhigh":
			return v
		case "medium":
			return "high"
		case "max":
			return "xhigh"
		case "minimal":
			return "low"
		default:
			return "off"
		}
	default:
		return "off"
	}
}

func x90TemplatePayload(messages []x90Message, effort string, countOnly bool) map[string]any {
	payload := map[string]any{
		"type":     "template",
		"messages": messages,
	}
	if countOnly {
		payload["count_only"] = true
	}
	if effort != "off" {
		payload["think"] = effort
	}
	return payload
}

type x90PreparedEntry struct {
	digest [32]byte
	id     uint64
}

var (
	x90PreparedMu    sync.Mutex
	x90PreparedBySrv = make(map[*x90Server]x90PreparedEntry)
)

func x90MessagesDigest(effort string, messages []x90Message) [32]byte {
	h := sha256.New()
	var lenBuf [8]byte
	writeStr := func(s string) {
		binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(s)))
		_, _ = h.Write(lenBuf[:])
		_, _ = h.Write([]byte(s))
	}
	writeStr(effort)
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(messages)))
	_, _ = h.Write(lenBuf[:])
	for _, m := range messages {
		writeStr(m.Role)
		writeStr(m.Content)
		writeStr(m.Thinking)
	}
	var sum [32]byte
	copy(sum[:], h.Sum(nil))
	return sum
}

func x90StorePrepared(s *x90Server, digest [32]byte, id uint64) {
	if s == nil || id == 0 {
		return
	}
	x90PreparedMu.Lock()
	x90PreparedBySrv[s] = x90PreparedEntry{digest: digest, id: id}
	x90PreparedMu.Unlock()
}

func x90TakePrepared(s *x90Server, digest [32]byte) uint64 {
	if s == nil {
		return 0
	}
	x90PreparedMu.Lock()
	defer x90PreparedMu.Unlock()
	ent, ok := x90PreparedBySrv[s]
	delete(x90PreparedBySrv, s)
	if ok && ent.digest == digest {
		return ent.id
	}
	return 0
}

func x90PreparePayload(messages []x90Message, effort string) map[string]any {
	payload := x90TemplatePayload(messages, effort, true)
	payload["prepare"] = true
	return payload
}

func x90ChatPayload(s *x90Server, messages []x90Message, effort string) map[string]any {
	digest := x90MessagesDigest(effort, messages)
	if pid := x90TakePrepared(s, digest); pid != 0 {
		payload := map[string]any{
			"type":        "chat",
			"prepared_id": pid,
		}
		if effort != "off" {
			payload["think"] = effort
		}
		return payload
	}
	payload := map[string]any{
		"type":     "chat",
		"messages": messages,
	}
	if effort != "off" {
		payload["think"] = effort
	}
	return payload
}

type x90ThinkState int

const (
	x90ThinkEatPrefix x90ThinkState = iota
	x90ThinkCollecting
	x90ThinkEatContentPrefix
	x90ThinkContent
)

type x90ThinkStream struct {
	state        x90ThinkState
	allowOpenTag bool
	buf          strings.Builder
}

func newX90ThinkStream() *x90ThinkStream {
	return &x90ThinkStream{
		state:        x90ThinkEatPrefix,
		allowOpenTag: true,
	}
}

func (p *x90ThinkStream) add(chunk string, done bool) (thinking string, content string) {
	if p.state == x90ThinkContent && p.buf.Len() == 0 {
		return "", chunk
	}
	p.buf.WriteString(chunk)
	var thinkOut, contentOut strings.Builder
	for {
		t, c, again := p.step(done)
		thinkOut.WriteString(t)
		contentOut.WriteString(c)
		if !again {
			break
		}
	}
	return thinkOut.String(), contentOut.String()
}

func (p *x90ThinkStream) step(done bool) (string, string, bool) {
	switch p.state {
	case x90ThinkEatPrefix:
		trimmed := strings.TrimLeftFunc(p.buf.String(), unicode.IsSpace)
		p.buf.Reset()
		if trimmed == "" {
			return "", "", false
		}
		if p.allowOpenTag {
			if strings.HasPrefix(trimmed, x90ThinkOpenTag) {
				p.allowOpenTag = false
				after := strings.TrimLeftFunc(trimmed[len(x90ThinkOpenTag):], unicode.IsSpace)
				if after == "" {
					return "", "", false
				}
				p.state = x90ThinkCollecting
				p.buf.WriteString(after)
				return "", "", true
			}
			if !done && strings.HasPrefix(x90ThinkOpenTag, trimmed) {
				p.buf.WriteString(trimmed)
				return "", "", false
			}
			p.allowOpenTag = false
		}
		p.state = x90ThinkCollecting
		p.buf.WriteString(trimmed)
		return "", "", true

	case x90ThinkCollecting:
		acc := p.buf.String()
		if idx := strings.Index(acc, x90ThinkCloseTag); idx >= 0 {
			thinking := acc[:idx]
			after := strings.TrimLeftFunc(acc[idx+len(x90ThinkCloseTag):], unicode.IsSpace)
			p.buf.Reset()
			if after == "" && !done {
				p.state = x90ThinkEatContentPrefix
				return thinking, "", false
			}
			p.state = x90ThinkContent
			return thinking, after, false
		}
		if done {
			p.buf.Reset()
			return acc, "", false
		}
		ov := x90SuffixOverlap(acc, x90ThinkCloseTag)
		emit := acc[:len(acc)-ov]
		rem := acc[len(acc)-ov:]
		p.buf.Reset()
		p.buf.WriteString(rem)
		return emit, "", false

	case x90ThinkEatContentPrefix:
		trimmed := strings.TrimLeftFunc(p.buf.String(), unicode.IsSpace)
		p.buf.Reset()
		if trimmed == "" {
			return "", "", false
		}
		p.state = x90ThinkContent
		return "", trimmed, false

	case x90ThinkContent:
		out := p.buf.String()
		p.buf.Reset()
		return "", out, false

	default:
		p.state = x90ThinkContent
		out := p.buf.String()
		p.buf.Reset()
		return "", out, false
	}
}

func x90SuffixOverlap(s, tag string) int {
	for n := min(len(tag)-1, len(s)); n > 0; n-- {
		if strings.HasSuffix(s, tag[:n]) {
			return n
		}
	}
	return 0
}
