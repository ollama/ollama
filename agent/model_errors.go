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
	return strings.Contains(msg, "tool call") && (strings.Contains(msg, "pars") || strings.Contains(msg, "invalid"))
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
