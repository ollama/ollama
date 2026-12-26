package agent

import (
	"errors"
	"io"
	"net"
	"net/http"
	"strings"
	"syscall"
	"time"

	"github.com/ollama/ollama/api"
)

var modelRetryDelays = []time.Duration{time.Second, 2 * time.Second, 4 * time.Second}

func isToolCallParseError(err api.StatusError) bool {
	if err.StatusCode < 500 {
		return false
	}
	msg := strings.ToLower(err.ErrorMessage)
	// DeepSeek V4.1 reports which part of the call failed to parse.
	if strings.Contains(msg, "incomplete deepseek v4.1 tool ") ||
		strings.Contains(msg, "invalid deepseek v4.1 tool ") ||
		strings.Contains(msg, "deepseek v4.1 parameter ") {
		return true
	}
	if strings.Contains(msg, "expected 'call:' prefix") {
		return true
	}
	return (strings.Contains(msg, "tool call") || strings.Contains(msg, "call to tool")) &&
		(strings.Contains(msg, "pars") || strings.Contains(msg, "invalid") || strings.Contains(msg, "expected '"))
}

func isTransientModelError(err error) bool {
	var statusErr api.StatusError
	if errors.As(err, &statusErr) {
		switch statusErr.StatusCode {
		case http.StatusRequestTimeout, http.StatusTooManyRequests:
			return true
		}
		return statusErr.StatusCode >= 500
	}
	if errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, syscall.ECONNRESET) || errors.Is(err, syscall.ECONNREFUSED) {
		return true
	}
	var netErr net.Error
	return errors.As(err, &netErr) && netErr.Timeout()
}
