package logutil

import (
	"context"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

const LevelTrace slog.Level = -8

// NewLogger returns a text logger that writes the home folder as ~.
func NewLogger(w io.Writer, level slog.Level) *slog.Logger {
	sep := string(filepath.Separator)
	home, _ := os.UserHomeDir()
	home = strings.TrimRight(home, sep)
	homes := []string{home}
	// Windows paths are also written with forward slashes, for example in
	// URLs and in errors from libraries that use path rather than filepath.
	if slash := strings.ReplaceAll(home, `\`, "/"); slash != home {
		homes = append(homes, slash)
	}

	return slog.New(slog.NewTextHandler(w, &slog.HandlerOptions{
		Level:     level,
		AddSource: true,
		ReplaceAttr: func(_ []string, attr slog.Attr) slog.Attr {
			switch attr.Key {
			case slog.LevelKey:
				switch attr.Value.Any().(slog.Level) {
				case LevelTrace:
					attr.Value = slog.StringValue("TRACE")
				}
			case slog.SourceKey:
				if source, ok := attr.Value.Any().(*slog.Source); ok {
					source.File = filepath.Base(source.File)
				}
			default:
				if kind := attr.Value.Kind(); home != "" && (kind == slog.KindString || kind == slog.KindAny) {
					s := fmt.Sprintf("%+v", attr.Value.Any())
					if short := shortenHome(s, homes); short != s {
						attr.Value = slog.StringValue(short)
					}
				}
			}
			return attr
		},
	}))
}

// shortenHome writes home as ~ wherever it appears as a whole path, not only
// when a separator follows it: a log line naming the home folder itself, or
// ending a quoted or punctuated path there, should not leak it either. A
// sibling folder that merely starts with the same characters is left alone.
func shortenHome(s string, homes []string) string {
	found := false
	for _, home := range homes {
		if home != "" && strings.Contains(s, home) {
			found = true
			break
		}
	}
	if !found {
		return s
	}

	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); {
		matched := ""
		for _, home := range homes {
			if home == "" || !strings.HasPrefix(s[i:], home) {
				continue
			}
			rest := s[i+len(home):]
			if rest == "" {
				matched = home
				break
			}
			if r, _ := utf8.DecodeRuneInString(rest); !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '.' && r != '_' && r != '-' {
				matched = home
				break
			}
		}
		if matched == "" {
			b.WriteByte(s[i])
			i++
			continue
		}
		b.WriteByte('~')
		i += len(matched)
	}
	return b.String()
}

type key string

func Trace(msg string, args ...any) {
	TraceContext(context.WithValue(context.TODO(), key("skip"), 1), msg, args...)
}

func TraceContext(ctx context.Context, msg string, args ...any) {
	if logger := slog.Default(); logger.Enabled(ctx, LevelTrace) {
		skip, _ := ctx.Value(key("skip")).(int)
		pc, _, _, _ := runtime.Caller(1 + skip)
		record := slog.NewRecord(time.Now(), LevelTrace, msg, pc)
		record.Add(args...)
		logger.Handler().Handle(ctx, record)
	}
}
