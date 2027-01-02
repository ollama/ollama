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

	buf.Reset()
	logger.Info("home", "path", home, "error", errors.New("open "+home+": permission denied"))
	if got := buf.String(); strings.Contains(got, "jo") || strings.Count(got, "~") != 2 {
		t.Errorf("home folder itself in log: %s", got)
	}
}

func TestShortenHome(t *testing.T) {
	for _, tt := range []struct {
		name  string
		s     string
		homes []string
		want  string
	}{
		{"child", "/Users/jo/model", []string{"/Users/jo"}, "~/model"},
		{"home itself", "/Users/jo", []string{"/Users/jo"}, "~"},
		{"punctuated", "open /Users/jo: permission denied", []string{"/Users/jo"}, "open ~: permission denied"},
		{"quoted", `path="/Users/jo"`, []string{"/Users/jo"}, `path="~"`},
		{"sibling", "/Users/jonny/model", []string{"/Users/jo"}, "/Users/jonny/model"},
		{"sibling with suffix", "/Users/jo.bak/model", []string{"/Users/jo"}, "/Users/jo.bak/model"},
		{"windows", `C:\Users\jo\model`, []string{`C:\Users\jo`, "C:/Users/jo"}, `~\model`},
		{"windows forward slashes", "C:/Users/jo/model", []string{`C:\Users\jo`, "C:/Users/jo"}, "~/model"},
		{"windows home itself", `C:\Users\jo`, []string{`C:\Users\jo`, "C:/Users/jo"}, "~"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := shortenHome(tt.s, tt.homes); got != tt.want {
				t.Errorf("shortenHome(%q) = %q, want %q", tt.s, got, tt.want)
			}
		})
	}
}
