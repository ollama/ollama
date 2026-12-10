package server

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"mime"
	"net/http"
	"slices"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/anthropic"
	"github.com/ollama/ollama/openai"
)

type cloudProxyStream struct {
	path      string
	sse       bool
	terminal  bool
	responses cloudProxyResponses
}

func newCloudProxyStream(path string, resp *http.Response) *cloudProxyStream {
	if resp.StatusCode != http.StatusOK {
		return nil
	}
	for _, encoding := range resp.Header.Values("Content-Encoding") {
		if encoding = strings.TrimSpace(encoding); encoding != "" && !strings.EqualFold(encoding, "identity") {
			return nil
		}
	}
	mediaType, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	switch path {
	case "/api/chat", "/api/generate":
		if mediaType == "application/x-ndjson" {
			return &cloudProxyStream{path: path}
		}
	case "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses":
		if mediaType == "text/event-stream" {
			return &cloudProxyStream{path: path, sse: true}
		}
	}
	return nil
}

// copy reports whether an upstream read failed. Flush complete records
// immediately and keep only the current record until its boundary arrives.
func (s *cloudProxyStream) copy(w http.ResponseWriter, src io.Reader) (interrupted bool, err error) {
	reader := cloudProxyFrameReader{reader: bufio.NewReader(src), sse: s.sse}
	flusher, _ := w.(http.Flusher)
	var frame []byte
	for {
		frame, err = reader.readFrame(frame[:0])
		if err != nil && err != io.EOF {
			return true, err
		}
		if len(frame) != 0 {
			if _, writeErr := w.Write(frame); writeErr != nil {
				return false, writeErr
			}
			if flusher != nil {
				flusher.Flush()
			}
			if !s.terminal && err == nil {
				s.observe(frame)
			}
		}
		if err == io.EOF {
			return false, nil
		}
	}
}

// observe inspects only complete frames that were forwarded to the client.
func (s *cloudProxyStream) observe(frame []byte) {
	if !s.sse {
		var record struct {
			Done bool `json:"done"`
		}
		s.terminal = json.Unmarshal(frame, &record) == nil && record.Done
		return
	}

	event, data := cloudProxySSEFields(frame)
	switch s.path {
	case "/v1/messages":
		if string(event) == "message_stop" {
			var message struct {
				Type string `json:"type"`
			}
			s.terminal = json.Unmarshal(data, &message) == nil && message.Type == "message_stop"
		}
	case "/v1/responses":
		s.terminal = s.responses.observe(data)
	default:
		s.terminal = bytes.Equal(data, []byte("[DONE]"))
	}
}

type cloudProxyFrameReader struct {
	reader  *bufio.Reader
	sse     bool
	afterCR bool
}

func (r *cloudProxyFrameReader) readFrame(frame []byte) ([]byte, error) {
	if !r.sse {
		for {
			line, err := r.reader.ReadSlice('\n')
			frame = append(frame, line...)
			if err != bufio.ErrBufferFull {
				return frame, err
			}
		}
	}

	// SSE ends an event with a blank line. Each line can end in LF, CRLF,
	// or a bare CR, and the CRLF pair can straddle two reads.
	lineStart := 0
	for {
		b, err := r.reader.ReadByte()
		if err != nil {
			return frame, err
		}
		frame = append(frame, b)
		if r.afterCR && b == '\n' {
			r.afterCR = false
			if len(frame) == 1 {
				// The preceding CR already ended a frame.
				return frame, nil
			}
			lineStart = len(frame)
			continue
		}
		r.afterCR = b == '\r'
		if b != '\n' && b != '\r' {
			continue
		}
		// A standalone comment can be a heartbeat with no blank line.
		if len(frame)-1 != lineStart && !(lineStart == 0 && frame[0] == ':') {
			lineStart = len(frame)
			continue
		}
		// Include the LF of a buffered CRLF without waiting on the upstream.
		if r.afterCR && r.reader.Buffered() > 0 {
			next, _ := r.reader.Peek(1)
			if next[0] == '\n' {
				_, _ = r.reader.Discard(1)
				frame = append(frame, '\n')
				r.afterCR = false
			}
		}
		return frame, nil
	}
}

func (s *cloudProxyStream) writeError(c *gin.Context, message string) error {
	if s.terminal {
		return nil
	}

	var event string
	var payload any
	switch s.path {
	case "/api/chat", "/api/generate":
		payload = gin.H{"error": message}
	case "/v1/messages":
		event = "error"
		response := anthropic.NewError(http.StatusInternalServerError, message)
		payload = anthropic.StreamErrorEvent{Type: response.Type, Error: response.Error}
	case "/v1/responses":
		if !c.Writer.Written() {
			c.Header("Content-Type", "application/json")
			c.JSON(http.StatusBadGateway, openai.NewError(http.StatusBadGateway, message))
			return nil
		}
		event, payload = s.responses.failure(message)
	default:
		payload = openai.NewError(http.StatusInternalServerError, message)
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}

	var frame []byte
	switch {
	case !s.sse:
		frame = append(data, '\n')
	case event != "":
		frame = fmt.Appendf(nil, "event: %s\ndata: %s\n\n", event, data)
	default:
		frame = fmt.Appendf(nil, "data: %s\n\ndata: [DONE]\n\n", data)
	}
	if _, err := c.Writer.Write(frame); err != nil {
		return err
	}
	c.Writer.Flush()
	return nil
}

func cloudProxySSEFields(frame []byte) (event, data []byte) {
	var hasData bool
	for frame = bytes.TrimPrefix(frame, []byte("\xef\xbb\xbf")); len(frame) > 0; {
		line := frame
		if end := bytes.IndexAny(frame, "\r\n"); end >= 0 {
			line, frame = frame[:end], frame[end+1:]
		} else {
			frame = nil
		}
		field, value, _ := bytes.Cut(line, []byte(":"))
		value = bytes.TrimPrefix(value, []byte(" "))
		switch string(field) {
		case "event":
			event = value
		case "data":
			if hasData {
				data = append(append(data, '\n'), value...)
			} else {
				data = value[:len(value):len(value)]
				hasData = true
			}
		}
	}
	return event, data
}

// cloudProxyResponses holds the state needed for a terminal response.failed
// event while forwarding the upstream SSE bytes as received.
type cloudProxyResponses struct {
	response     map[string]json.RawMessage
	completed    map[int]json.RawMessage
	nextSequence int
}

func (s *cloudProxyResponses) observe(data []byte) (terminal bool) {
	var event struct {
		Type           string                     `json:"type"`
		SequenceNumber *int                       `json:"sequence_number"`
		Response       map[string]json.RawMessage `json:"response"`
		OutputIndex    *int                       `json:"output_index"`
		Item           json.RawMessage            `json:"item"`
	}
	if json.Unmarshal(data, &event) != nil {
		return false
	}
	if event.SequenceNumber != nil && *event.SequenceNumber >= s.nextSequence {
		s.nextSequence = *event.SequenceNumber + 1
	}
	switch event.Type {
	case "response.created", "response.queued", "response.in_progress":
		var id string
		if json.Unmarshal(event.Response["id"], &id) == nil && id != "" {
			s.response = event.Response
		}
	case "response.output_item.done":
		if event.OutputIndex != nil && *event.OutputIndex >= 0 && len(event.Item) > 0 {
			if s.completed == nil {
				s.completed = make(map[int]json.RawMessage)
			}
			s.completed[*event.OutputIndex] = event.Item
		}
	case "response.completed", "response.failed", "response.incomplete":
		return true
	}
	return false
}

func (s *cloudProxyResponses) failure(message string) (string, any) {
	const code = "server_error"
	if s.response == nil {
		// A heartbeat can commit the stream before the cloud creates a response.
		return "error", gin.H{
			"type": "error", "sequence_number": s.nextSequence,
			"code": code, "message": message, "param": nil,
		}
	}
	response := make(map[string]any, len(s.response))
	for key, value := range s.response {
		response[key] = value
	}
	response["status"] = "failed"
	response["incomplete_details"] = nil
	response["error"] = openai.ResponsesError{Code: code, Message: message}
	if len(s.completed) > 0 {
		var output []json.RawMessage
		_ = json.Unmarshal(s.response["output"], &output)
		for index, item := range output {
			if _, done := s.completed[index]; !done {
				s.completed[index] = item
			}
		}
		output = output[:0]
		for _, index := range slices.Sorted(maps.Keys(s.completed)) {
			output = append(output, s.completed[index])
		}
		response["output"] = output
	}
	return "response.failed", gin.H{
		"type": "response.failed", "sequence_number": s.nextSequence, "response": response,
	}
}
