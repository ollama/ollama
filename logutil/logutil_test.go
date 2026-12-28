package logutil

import (
	"bytes"
	"errors"
	"log/slog"
	"path/filepath"
	"strings"
	"testing"
)

func TestNewLoggerAllowsSourceAttr(t *testing.T) {
	var buf bytes.Buffer
	logger := NewLogger(&buf, slog.LevelDebug)

	logger.Debug("message", "source", "runtime")

	if !strings.Contains(buf.String(), `source=runtime`) {
		t.Fatalf("expected user source attr in log, got %q", buf.String())
	}
}

func TestNewLoggerShortensHome(t *testing.T) {
	home := filepath.Join(t.TempDir(), "jo")
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	model := filepath.Join(home, "model")

	var buf bytes.Buffer
	logger := NewLogger(&buf, LevelTrace)
	logger.With("path", model).Info("load "+model, slog.Group("g", "paths", []string{model}), "error", errors.New("open "+model))
	if got := buf.String(); strings.Contains(got, "jo") || strings.Count(got, "~") != 4 {
		t.Errorf("home folder in log: %s", got)
	}

	buf.Reset()
	logger.Info("sibling", "path", home+"nny")
	if got := buf.String(); !strings.Contains(got, "jonny") || strings.Contains(got, "~") {
		t.Errorf("log changed too much: %s", got)
	}
}
