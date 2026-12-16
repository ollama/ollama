//go:build harmonyos && harmony_ark

package llm

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	child "github.com/ollama/ollama/internal/harmonychild"
)

func arkX90Library(numCtx int) (string, int, error) {
	name, capacity := "libollama_x90_short.so", x90Short
	if numCtx > x90Short {
		name, capacity = "libollama_x90_long.so", x90Long
	}
	path := filepath.Join(child.Root, name)
	fi, err := os.Lstat(path)
	if err != nil || !fi.Mode().IsRegular() {
		return "", 0, errors.New("missing X90 service library")
	}
	return path, capacity, nil
}

type arkWriter struct{ process *child.Process }

func (w arkWriter) Write(b []byte) (int, error) { return w.process.Channel.Write(b) }
func (w arkWriter) Close() error                { return w.process.CloseWrite() }

func startArkX90(first, second string, numCtx int) (*x90Server, error) {
	_, capacity, err := arkX90Library(numCtx)
	if err != nil {
		return nil, err
	}
	if len(first) >= 4096 || len(second) >= 4096 || strings.ContainsAny(first+second, "\r\n\x00") {
		return nil, errors.New("invalid X90 checkpoint path")
	}
	role := byte('s')
	if capacity == x90Long {
		role = 'l'
	}
	p, err := child.Launch(role)
	if err != nil {
		return nil, err
	}
	if _, err = io.WriteString(p.Channel, first+"\n"+second+"\n"); err != nil {
		_ = p.CloseWrite()
		_ = p.Channel.Close()
		return nil, fmt.Errorf("starting X90 worker: %w", err)
	}
	s := &x90Server{path: first, capacity: capacity, arkPID: p.PID, in: arkWriter{p}, out: p.Channel,
		lines: bufio.NewScanner(p.Channel), slot: make(chan struct{}, 1), done: make(chan struct{})}
	s.lines.Buffer(make([]byte, 64<<10), 32<<20)
	go func() {
		p.Wait()
		close(s.done)
	}()
	return s, nil
}
