package server

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/anthropic"
	"github.com/ollama/ollama/openai"
)

type cloudProxyStream struct {
	path     string
	terminal bool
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
	switch path {
	case "/v1/chat/completions", "/v1/completions", "/v1/messages":
		if mediaType, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type")); mediaType == "text/event-stream" {
			return &cloudProxyStream{path: path}
		}
	}
	return nil
}

// copy reports whether an upstream read failed. Flush complete events
// immediately and keep only the current event until its blank line arrives.
func (s *cloudProxyStream) copy(w http.ResponseWriter, src io.Reader) (interrupted bool, err error) {
	reader := bufio.NewReader(src)
	flusher, _ := w.(http.Flusher)
	var frame []byte
	for {
		frame, err = readCloudProxySSEFrame(reader, frame[:0])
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

// observe inspects only complete events that were forwarded to the client.
func (s *cloudProxyStream) observe(frame []byte) {
	event, data := cloudProxySSEFields(frame)
	if s.path == "/v1/messages" {
		if string(event) == "message_stop" {
			var message struct {
				Type string `json:"type"`
			}
			s.terminal = json.Unmarshal(data, &message) == nil && message.Type == "message_stop"
		}
		return
	}
	s.terminal = bytes.Equal(data, []byte("[DONE]"))
}

// readCloudProxySSEFrame returns the next event, which ends at a blank line.
// A comment line on its own is returned immediately because servers send
// it as a heartbeat without a blank line. Lines end in LF or CRLF.
func readCloudProxySSEFrame(r *bufio.Reader, frame []byte) ([]byte, error) {
	lineStart := 0
	for {
		line, err := r.ReadSlice('\n')
		frame = append(frame, line...)
		if err == bufio.ErrBufferFull {
			continue
		}
		if err != nil {
			return frame, err
		}
		line = frame[lineStart:]
		if len(bytes.TrimRight(line, "\r\n")) == 0 || (lineStart == 0 && line[0] == ':') {
			return frame, nil
		}
		lineStart = len(frame)
	}
}

func (s *cloudProxyStream) writeError(c *gin.Context, message string) error {
	if s.terminal {
		return nil
	}

	var frame []byte
	if s.path == "/v1/messages" {
		response := anthropic.NewError(http.StatusInternalServerError, message)
		data, err := json.Marshal(anthropic.StreamErrorEvent{Type: response.Type, Error: response.Error})
		if err != nil {
			return err
		}
		frame = fmt.Appendf(nil, "event: error\ndata: %s\n\n", data)
	} else {
		data, err := json.Marshal(openai.NewError(http.StatusInternalServerError, message))
		if err != nil {
			return err
		}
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
	for line := range bytes.SplitSeq(bytes.TrimPrefix(frame, []byte("\xef\xbb\xbf")), []byte("\n")) {
		field, value, _ := bytes.Cut(bytes.TrimSuffix(line, []byte("\r")), []byte(":"))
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
