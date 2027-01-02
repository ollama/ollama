package tools

import (
	"bytes"
	"errors"
	"io"
	"os"
	"slices"
	"strings"
	"sync"

	"github.com/ollama/ollama/agent"
)

const (
	shellOutputBudget = 128 << 20
	maxLogHandles     = 64
)

// ShellOutputs owns a conversation's logs. Keep the original handles so a
// trusted read never reopens a path supplied by the model.
type ShellOutputs struct {
	mu      sync.Mutex
	files   []savedLog // oldest first
	used    int64
	budget  int64 // zero uses shellOutputBudget
	pending *pendingLog
	closed  bool
}

type savedLog struct {
	file *os.File
	info os.FileInfo
}

func (log savedLog) current() bool {
	info, err := os.Lstat(log.file.Name())
	return err == nil && os.SameFile(log.info, info) && info.Size() == log.info.Size() && info.ModTime().Equal(log.info.ModTime())
}

func (o *ShellOutputs) limit() int64 {
	if o.budget > 0 {
		return o.budget
	}
	return shellOutputBudget
}

// Only materialize a file once the stream differs from every retained log.
// A replay at capacity therefore needs neither another file nor an eviction.
type pendingLog struct {
	file    *os.File
	matches []savedLog
	size    int64
	scratch []byte
}

func (o *ShellOutputs) start() *pendingLog {
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.closed || o.pending != nil {
		return nil
	}
	o.pending = &pendingLog{}
	for _, log := range o.files {
		if log.current() {
			o.pending.matches = append(o.pending.matches, log)
		}
	}
	return o.pending
}

func (p *pendingLog) matchesBytes(log savedLog, data []byte) bool {
	if log.info.Size() < p.size+int64(len(data)) {
		return false
	}
	if p.scratch == nil {
		p.scratch = make([]byte, 32<<10)
	}
	for offset := p.size; len(data) > 0; {
		block := p.scratch[:min(len(p.scratch), len(data))]
		if _, err := log.file.ReadAt(block, offset); err != nil || !bytes.Equal(block, data[:len(block)]) {
			return false
		}
		offset += int64(len(block))
		data = data[len(block):]
	}
	return true
}

func (o *ShellOutputs) evict() {
	old := o.files[0]
	o.files = o.files[1:]
	o.used -= old.info.Size()
	removeShellLog(old.file)
}

func currentSource(matches []savedLog) (savedLog, bool) {
	for i := len(matches) - 1; i >= 0; i-- {
		if matches[i].current() {
			return matches[i], true
		}
	}
	return savedLog{}, false
}

// A new stream may share a prefix with a retained file. Stream that prefix
// from its handle unless the budget requires evicting the source itself.
func (o *ShellOutputs) materialize(p *pendingLog, sources []savedLog) bool {
	var source savedLog
	if p.size > 0 {
		var ok bool
		source, ok = currentSource(sources)
		if !ok {
			return false
		}
	}
	f, err := os.CreateTemp("", "ollama-output-*.log")
	if err != nil {
		return false
	}
	if p.size == 0 {
		p.file = f
		return true
	}
	for o.used+p.size > o.limit() && o.files[0].file != source.file {
		o.evict()
	}
	if o.used+p.size > o.limit() {
		buf := make([]byte, p.size)
		if _, err := source.file.ReadAt(buf, 0); err != nil {
			removeShellLog(f)
			return false
		}
		o.evict()
		_, err = f.Write(buf)
	} else {
		_, err = io.CopyN(f, io.NewSectionReader(source.file, 0, p.size), p.size)
	}
	if err != nil {
		removeShellLog(f)
		return false
	}
	p.file = f
	return true
}

func (o *ShellOutputs) write(p *pendingLog, data []byte) int {
	o.mu.Lock()
	defer o.mu.Unlock()
	if p != o.pending || p.size == o.limit() {
		return 0
	}
	data = data[:min(int64(len(data)), o.limit()-p.size)]
	if p.file == nil {
		var sources []savedLog
		if len(p.matches) > 0 {
			sources = slices.Clone(p.matches)
			p.matches = slices.DeleteFunc(p.matches, func(log savedLog) bool {
				return !p.matchesBytes(log, data)
			})
		}
		if len(p.matches) > 0 {
			p.size += int64(len(data))
			return len(data)
		}
		if !o.materialize(p, sources) {
			return 0
		}
	}
	for o.used+p.size+int64(len(data)) > o.limit() {
		o.evict()
	}
	n, _ := p.file.Write(data)
	p.size += int64(n)
	return n
}

func (o *ShellOutputs) finish(p *pendingLog) string {
	o.mu.Lock()
	defer o.mu.Unlock()
	if p != o.pending {
		return ""
	}
	o.pending = nil
	if p.file == nil {
		for _, log := range p.matches {
			if log.info.Size() == p.size && log.current() {
				return log.file.Name()
			}
		}
		if len(p.matches) == 0 || !o.materialize(p, p.matches) {
			return ""
		}
	}
	info, err := p.file.Stat()
	log := savedLog{file: p.file, info: info}
	if err != nil || info.Size() != p.size || p.size == 0 || !log.current() {
		removeShellLog(p.file)
		return ""
	}
	if len(o.files) >= maxLogHandles {
		o.evict()
	}
	o.files = append(o.files, log)
	o.used += p.size
	return p.file.Name()
}

func removeShellLog(f *os.File) {
	original, err := f.Stat()
	f.Close()
	if err == nil {
		if current, err := os.Lstat(f.Name()); err == nil && os.SameFile(original, current) {
			os.Remove(f.Name())
		}
	}
}

func (o *ShellOutputs) Clear() {
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.pending != nil && o.pending.file != nil {
		removeShellLog(o.pending.file)
	}
	o.pending = nil
	for _, log := range o.files {
		removeShellLog(log.file)
	}
	o.files = nil
	o.used = 0
}

func (o *ShellOutputs) Close() {
	o.mu.Lock()
	o.closed = true
	o.mu.Unlock()
	o.Clear()
}

func (o *ShellOutputs) reader(path string) (*io.SectionReader, error) {
	if o == nil {
		return nil, nil
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	for _, log := range o.files {
		if path != log.file.Name() {
			continue
		}
		if !log.current() {
			return nil, errors.New("command output log has changed or disappeared")
		}
		return io.NewSectionReader(log.file, 0, log.info.Size()), nil
	}
	return nil, nil
}

// Referenced gives the reviewer context only for logs named in shell commands.
// It never grants permission to run a command.
func (o *ShellOutputs) Referenced(calls []agent.ApprovalToolCall) []string {
	o.mu.Lock()
	defer o.mu.Unlock()
	var paths []string
	for _, log := range o.files {
		path := log.file.Name()
		for _, call := range calls {
			command, _ := call.Args["command"].(string)
			if call.ToolName != shellToolName() || !referencesLog(command, path) {
				continue
			}
			if log.current() {
				paths = append(paths, path)
			}
			break
		}
	}
	return paths
}

func referencesLog(command, path string) bool {
	return strings.Contains(command, `"`+path+`"`) || strings.Contains(command, "'"+path+"'") ||
		slices.Contains(strings.Fields(command), path)
}
