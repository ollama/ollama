//go:build windows || darwin || linux

package server

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/app/logrotate"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/envconfig"
)

const restartDelay = time.Second

// Server is a managed ollama server process
type Server struct {
	store *store.Store
	bin   string // resolved path to `ollama`
	log   io.WriteCloser
	dev   bool // true if running with the dev flag

	// OnChild reports when a supervised child starts and when it exits.
	OnChild func(running bool)
}

type InferenceCompute struct {
	Library string
	Variant string
	Compute string
	Driver  string
	Name    string
	VRAM    string
}

type InferenceInfo struct {
	Computes             []InferenceCompute
	DefaultContextLength int
}

func New(s *store.Store, devMode bool) *Server {
	p := resolvePath("ollama")
	return &Server{store: s, bin: p, dev: devMode}
}

func resolvePath(name string) string {
	// look in the app bundle first
	if exe, _ := os.Executable(); exe != "" {
		var dir string
		if runtime.GOOS == "windows" {
			dir = filepath.Dir(exe)
		} else {
			dir = filepath.Join(filepath.Dir(exe), "..", "Resources")
		}
		if _, err := os.Stat(filepath.Join(dir, name)); err == nil {
			return filepath.Join(dir, name)
		}
	}

	// check the development dist path
	for _, path := range []string{
		filepath.Join("dist", runtime.GOOS, name),
		filepath.Join("dist", runtime.GOOS+"-"+runtime.GOARCH, name),
	} {
		if _, err := os.Stat(path); err == nil {
			return path
		}
	}

	// fallback to system path
	if p, _ := exec.LookPath(name); p != "" {
		return p
	}

	return name
}

// splitCommandLine splits a process command line into arguments, honoring
// double quotes so executable paths containing spaces stay intact.
func splitCommandLine(line string) []string {
	var (
		args    []string
		current strings.Builder
		started bool
		quoted  bool
		escaped bool
	)
	for i := range len(line) {
		c := line[i]
		switch {
		case escaped:
			current.WriteByte(c)
			escaped = false
			started = true
		case c == '\\' && quoted && i+1 < len(line) && (line[i+1] == '"' || line[i+1] == '\\'):
			escaped = true
		case c == '"':
			quoted = !quoted
			started = true
		case (c == ' ' || c == '\t' || c == '\n') && !quoted:
			if started {
				args = append(args, current.String())
				current.Reset()
				started = false
			}
		default:
			current.WriteByte(c)
			started = true
		}
	}
	if started {
		args = append(args, current.String())
	}
	return args
}

// restrictedHost returns the loopback address matching the endpoint's address
// family when the endpoint binds a wildcard address.
func restrictedHost(endpoint *url.URL) (string, bool) {
	if endpoint == nil || endpoint.Scheme == "unix" {
		return "", false
	}
	host := endpoint.Hostname()
	ip := net.ParseIP(host)
	wildcard := host == "" || (ip != nil && ip.IsUnspecified())
	if !wildcard {
		return "", false
	}
	if ip != nil && ip.To4() == nil {
		return "::1", true
	}
	return "127.0.0.1", true
}

func originsAllowAny(origins string) bool {
	for _, origin := range strings.Split(origins, ",") {
		if strings.TrimSpace(origin) == "*" {
			return true
		}
	}
	return false
}

func ollamaServeArgs(args []string) bool {
	if len(args) < 2 {
		return false
	}

	switch strings.Trim(filepath.Base(args[0]), `"`) {
	case "ollama", "ollama.exe":
	default:
		return false
	}

	for _, rawArg := range args[1:] {
		arg := strings.Trim(rawArg, `"`)
		if strings.HasPrefix(arg, "-") {
			continue
		}

		return arg == "serve" || arg == "start"
	}

	return false
}

// cleanup checks the pid file for a running ollama process
// and shuts it down gracefully if it is running
func cleanup() error {
	path := pidFile
	data, err := os.ReadFile(path)
	if os.IsNotExist(err) && legacyPIDFile != path {
		// Upgrade from a pid file written before records were scoped to the
		// endpoint.
		path = legacyPIDFile
		data, err = os.ReadFile(path)
	}
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	defer os.Remove(path)

	line := strings.TrimSpace(string(data))
	if line == "" {
		return nil
	}
	pidField, identity, _ := strings.Cut(line, " ")
	pid, err := strconv.Atoi(pidField)
	if err != nil {
		return err
	}
	if identity != "" {
		// An identity (Linux start time, Darwin launch time) tells us whether
		// this PID still belongs to the child we left behind. Without a
		// readable identity we cannot prove ownership, so leave it alone.
		identity = strings.TrimSpace(identity)
		if id := processIdentity(pid); id == "" || id != identity {
			slog.Debug("pid file identity does not match, not stopping it", "pid", pid)
			return nil
		}
	} else if !legacyProcessMatch(pid) {
		slog.Debug("pid file has no identity we can verify, not stopping it", "pid", pid)
		return nil
	}

	proc, err := os.FindProcess(pid)
	if err != nil {
		return nil
	}

	ok, err := terminated(pid)
	if err != nil {
		slog.Debug("cleanup: error checking if terminated", "pid", pid, "err", err)
	}
	if ok {
		return nil
	}

	slog.Info("detected previous ollama process, cleaning up", "pid", pid)
	return stop(proc)
}

// writePIDFile records the child PID. On Linux it also stores the process
// start time so a later cleanup can tell a reused PID from our own.
func writePIDFile(pid int) error {
	value := strconv.Itoa(pid)
	if id := processIdentity(pid); id != "" {
		value += " " + id
	}
	return os.WriteFile(pidFile, []byte(value), 0o644)
}

// clearPIDFile removes the pid file when it still describes the given child.
func clearPIDFile(pid int) {
	data, err := os.ReadFile(pidFile)
	if err != nil {
		return
	}
	fields := strings.Fields(string(data))
	if len(fields) == 0 || fields[0] != strconv.Itoa(pid) {
		return
	}
	if err := os.Remove(pidFile); err != nil && !errors.Is(err, os.ErrNotExist) {
		slog.Debug("failed to remove pid file", "file", pidFile, "err", err)
	}
}

// stop waits for a process with the provided pid to exit by polling
// `terminated(pid)`. If the process has not exited within 5 seconds, it logs a
// warning and kills the process.
func stop(proc *os.Process) error {
	if proc == nil {
		return nil
	}

	if err := terminate(proc); err != nil {
		slog.Warn("graceful terminate failed, killing", "err", err)
		return proc.Kill()
	}

	deadline := time.NewTimer(5 * time.Second)
	defer deadline.Stop()

	for {
		select {
		case <-deadline.C:
			slog.Warn("timeout waiting for graceful shutdown; killing", "pid", proc.Pid)
			return proc.Kill()
		default:
			ok, err := terminated(proc.Pid)
			if err != nil {
				slog.Error("error checking if ollama process is terminated", "err", err)
				return err
			}
			if ok {
				return nil
			}
			time.Sleep(10 * time.Millisecond)
		}
	}
}

func (s *Server) Run(ctx context.Context) error {
	l, err := openRotatingLog()
	if err != nil {
		return err
	}
	s.log = l
	defer s.log.Close()

	if err := cleanup(); err != nil {
		slog.Warn("failed to cleanup previous ollama process", "err", err)
	}

	reaped := false
	for ctx.Err() == nil {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(restartDelay):
		}

		cmd, err := s.cmd(ctx)
		if err != nil {
			return err
		}

		if err := cmd.Start(); err != nil {
			return err
		}
		if s.OnChild != nil {
			s.OnChild(true)
		}

		err = writePIDFile(cmd.Process.Pid)
		if err != nil {
			slog.Warn("failed to write pid file", "file", pidFile, "err", err)
		}

		err = cmd.Wait()
		if s.OnChild != nil {
			s.OnChild(false)
		}
		clearPIDFile(cmd.Process.Pid)
		if err != nil && !errors.Is(err, context.Canceled) {
			var exitErr *exec.ExitError
			if errors.As(err, &exitErr) && exitErr.ExitCode() == 1 && !s.dev && !reaped {
				reaped = true
				// The port may be held by a stale server from a previous run.
				// Only platforms that can identify their own leftover process
				// are allowed to stop it.
				if reapServers() {
					slog.Debug("conflicting server stopped, waiting for port to be released")
					continue
				}
			}
			slog.Error("ollama exited", "err", err)
		}
	}
	return ctx.Err()
}

func (s *Server) cmd(ctx context.Context) (*exec.Cmd, error) {
	settings, err := s.store.Settings()
	if err != nil {
		return nil, err
	}

	cloudDisabled, err := s.store.CloudDisabled()
	if err != nil {
		return nil, err
	}

	cmd := commandContext(ctx, s.bin, "serve")
	cmd.Stdout, cmd.Stderr = s.log, s.log

	// Copy and mutate the environment to merge in settings the user has specified without dups
	env := map[string]string{}
	for _, kv := range os.Environ() {
		s := strings.SplitN(kv, "=", 2)
		env[s[0]] = s[1]
	}
	endpoint := envconfig.Host()
	if settings.Expose {
		host := "0.0.0.0"
		if ip := net.ParseIP(endpoint.Hostname()); ip != nil && ip.To4() == nil {
			host = "::"
		}
		if port := endpoint.Port(); port != "" {
			host = net.JoinHostPort(host, port)
		}
		env["OLLAMA_HOST"] = host
	} else if loopback, ok := restrictedHost(endpoint); ok {
		// Do not inherit a wildcard bind from the launch environment. Keep the
		// address family so the desktop still reaches the child.
		port := endpoint.Port()
		if port == "" {
			port = "11434"
		}
		env["OLLAMA_HOST"] = net.JoinHostPort(loopback, port)
	}
	if settings.Browser {
		env["OLLAMA_ORIGINS"] = "*"
	} else if origins, ok := env["OLLAMA_ORIGINS"]; ok && originsAllowAny(origins) {
		// Do not inherit a wildcard origin policy from the launch environment.
		delete(env, "OLLAMA_ORIGINS")
	}
	if settings.Models != "" {
		if _, err := os.Stat(settings.Models); err == nil {
			env["OLLAMA_MODELS"] = settings.Models
		} else {
			slog.Warn("models path not accessible, using default", "path", settings.Models, "err", err)
		}
	}
	if settings.ContextLength > 0 {
		env["OLLAMA_CONTEXT_LENGTH"] = strconv.Itoa(settings.ContextLength)
	}
	if cloudDisabled {
		env["OLLAMA_NO_CLOUD"] = "1"
	} else {
		env["OLLAMA_NO_CLOUD"] = "0"
	}
	cmd.Env = []string{}
	for k, v := range env {
		cmd.Env = append(cmd.Env, k+"="+v)
	}

	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		return stop(cmd.Process)
	}

	return cmd, nil
}

func openRotatingLog() (io.WriteCloser, error) {
	// TODO consider rotation based on size or time, not just every server invocation
	dir := filepath.Dir(serverLogPath)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("create log directory: %w", err)
	}

	logrotate.Rotate(serverLogPath)
	f, err := os.OpenFile(serverLogPath, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return nil, fmt.Errorf("open log file: %w", err)
	}
	return f, nil
}

// Attempt to retrieve inference compute information from the server
// log.  Set ctx to timeout to control how long to wait for the logs to appear
type inferenceParser struct {
	computeMarker    *regexp.Regexp
	defaultCtxMarker *regexp.Regexp
	defaultCtxRegex  *regexp.Regexp
	get              func(field, line string) string
}

func newInferenceParser() inferenceParser {
	computeMarker := regexp.MustCompile(`inference compute.*library=`)
	defaultCtxMarker := regexp.MustCompile(`vram-based default context`)
	defaultCtxRegex := regexp.MustCompile(`default_num_ctx=(\d+)`)

	q := `inference compute.*%s=["]([^"]*)["]`
	nq := `inference compute.*%s=(\S+)\s`
	type regex struct {
		q  *regexp.Regexp
		nq *regexp.Regexp
	}
	regexes := map[string]regex{
		"library": {
			q:  regexp.MustCompile(fmt.Sprintf(q, "library")),
			nq: regexp.MustCompile(fmt.Sprintf(nq, "library")),
		},
		"variant": {
			q:  regexp.MustCompile(fmt.Sprintf(q, "variant")),
			nq: regexp.MustCompile(fmt.Sprintf(nq, "variant")),
		},
		"compute": {
			q:  regexp.MustCompile(fmt.Sprintf(q, "compute")),
			nq: regexp.MustCompile(fmt.Sprintf(nq, "compute")),
		},
		"driver": {
			q:  regexp.MustCompile(fmt.Sprintf(q, "driver")),
			nq: regexp.MustCompile(fmt.Sprintf(nq, "driver")),
		},
		"name": {
			q:  regexp.MustCompile(fmt.Sprintf(q, "name")),
			nq: regexp.MustCompile(fmt.Sprintf(nq, "name")),
		},
		"total": {
			q:  regexp.MustCompile(fmt.Sprintf(q, "total")),
			nq: regexp.MustCompile(fmt.Sprintf(nq, "total")),
		},
	}
	get := func(field, line string) string {
		regex, ok := regexes[field]
		if !ok {
			slog.Warn("missing field", "field", field)
			return ""
		}
		match := regex.q.FindStringSubmatch(line)
		if len(match) > 1 {
			return match[1]
		}
		match = regex.nq.FindStringSubmatch(line)
		if len(match) > 1 {
			return match[1]
		}
		return ""
	}
	return inferenceParser{
		computeMarker:    computeMarker,
		defaultCtxMarker: defaultCtxMarker,
		defaultCtxRegex:  defaultCtxRegex,
		get:              get,
	}
}

func (p inferenceParser) scan(r io.Reader, info *InferenceInfo) bool {
	scanner := bufio.NewScanner(r)
	var computes []InferenceCompute
	var defaultCtx int
	found := false

	// A log that spans several server startups must report the latest block,
	// not the first one. The default-context line closes a block, so the next
	// compute line starts a new one.
	flush := func() {
		if len(computes) == 0 && defaultCtx == 0 {
			return
		}
		info.Computes = computes
		info.DefaultContextLength = defaultCtx
		found = true
		computes = nil
		defaultCtx = 0
	}

	for scanner.Scan() {
		line := scanner.Text()
		if p.computeMarker.MatchString(line) {
			if defaultCtx > 0 {
				computes = nil
				defaultCtx = 0
			}
			computes = append(computes, InferenceCompute{
				Library: p.get("library", line),
				Variant: p.get("variant", line),
				Compute: p.get("compute", line),
				Driver:  p.get("driver", line),
				Name:    p.get("name", line),
				VRAM:    p.get("total", line),
			})
			continue
		}
		if p.defaultCtxMarker.MatchString(line) {
			if match := p.defaultCtxRegex.FindStringSubmatch(line); len(match) > 1 {
				if numCtx, err := strconv.Atoi(match[1]); err == nil {
					defaultCtx = numCtx
				}
			}
			flush()
		}
	}
	flush()
	return found
}

func (p inferenceParser) scanJournal(ctx context.Context, info *InferenceInfo) bool {
	if userServiceActive(ctx) {
		out, err := exec.CommandContext(ctx, "journalctl", "--user", "-u", "ollama.service", "--no-pager", "-n", "2000").Output()
		if err == nil && len(out) > 0 && p.scan(bytes.NewReader(out), info) {
			return true
		}
	}
	out, err := exec.CommandContext(ctx, "journalctl", "-u", "ollama.service", "--no-pager", "-n", "2000").Output()
	return err == nil && len(out) > 0 && p.scan(bytes.NewReader(out), info)
}

func userServiceActive(ctx context.Context) bool {
	return exec.CommandContext(ctx, "systemctl", "--user", "is-active", "--quiet", "ollama.service").Run() == nil
}

// GetInferenceInfo retrieves inference compute details from the managed server
// log, falling back to the systemd user journal on Linux. It returns an empty
// result instead of an error when the details are not available yet.
func GetInferenceInfo(ctx context.Context) (*InferenceInfo, error) {
	info := &InferenceInfo{}
	parser := newInferenceParser()
	triedJournal := false
	for {
		select {
		case <-ctx.Done():
			return info, nil
		default:
		}
		file, err := os.Open(serverLogPath)
		if err == nil {
			found := parser.scan(file, info)
			file.Close()
			if found {
				return info, nil
			}
		} else {
			slog.Debug("failed to open server log", "log", serverLogPath, "error", err)
		}
		if runtime.GOOS == "linux" && !triedJournal {
			triedJournal = true
			if parser.scanJournal(ctx, info) {
				return info, nil
			}
		}
		time.Sleep(100 * time.Millisecond)
	}
}
