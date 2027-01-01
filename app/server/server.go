//go:build windows || darwin

package server

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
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

	// NotifyPortConflict, if set, is called when ollama cannot start because
	// addr is already in use by another process. It is invoked once per
	// conflict so the app can surface the problem to the user.
	NotifyPortConflict func(addr string)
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
	data, err := os.ReadFile(pidFile)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	defer os.Remove(pidFile)

	pid, err := strconv.Atoi(strings.TrimSpace(string(data)))
	if err != nil {
		return err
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
	notified := false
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

		err = os.WriteFile(pidFile, []byte(strconv.Itoa(cmd.Process.Pid)), 0o644)
		if err != nil {
			slog.Warn("failed to write pid file", "file", pidFile, "err", err)
		}

		if err = cmd.Wait(); err != nil && !errors.Is(err, context.Canceled) {
			if s.handlePortConflict(err, &reaped, &notified) {
				continue
			}
			slog.Error("ollama exited", "err", err)
		}
	}
	return ctx.Err()
}

// handlePortConflict inspects a non-canceled cmd.Wait error and, when it is
// caused by the configured address already being in use, handles it and
// reports true (the caller should retry). The first conflict reaps a stale
// ollama process; a persisting conflict means a foreign process holds the port,
// so the user is notified once via NotifyPortConflict. Any other failure
// returns false so the caller can log it normally.
func (s *Server) handlePortConflict(err error, reaped, notified *bool) bool {
	var exitErr *exec.ExitError
	// Skip anything that isn't an exit-1 (bind) failure. Also skip in dev mode:
	// the developer typically runs their own ollama server (see app/README.md),
	// so reaping it or showing a conflict dialog would be disruptive.
	if !errors.As(err, &exitErr) || exitErr.ExitCode() != 1 || s.dev {
		return false
	}

	// Probe the address the child actually binds, which depends on the Expose
	// setting (see cmd). Our child has already exited, so a failed bind proves a
	// foreign process holds the address rather than our own (just-exited) server.
	expose := false
	if settings, err := s.store.Settings(); err != nil {
		slog.Warn("failed to load settings for port conflict check", "err", err)
	} else {
		expose = settings.Expose
	}
	addr, inUse := addrInUse(expose)
	if !inUse {
		return false
	}

	// First time: a stale ollama process may hold the port. Reap it and retry
	// before bothering the user. Only mark it reaped on success so a failed
	// reap is retried on the next restart attempt rather than silently skipped.
	if !*reaped {
		if reapErr := reapServers(); reapErr != nil {
			slog.Warn("failed to stop existing ollama server, will retry", "err", reapErr)
		} else {
			*reaped = true
			slog.Debug("conflicting server stopped, waiting for port to be released")
			return true
		}
	}

	// Still in use after reaping → a foreign process holds the port. Tell the
	// user once, then keep retrying quietly so we recover automatically once the
	// port is freed.
	slog.Error("ollama cannot start: address already in use", "addr", addr)
	if !*notified && s.NotifyPortConflict != nil {
		*notified = true
		s.NotifyPortConflict(addr)
	}
	return true
}

// addrInUse reports the address the child server binds and whether it is
// already bound by another process. When expose is set the child binds all
// interfaces (0.0.0.0), matching cmd, so we probe that instead of the
// configured host. It returns true only when a bind attempt fails specifically
// because the address is in use — not for other errors.
func addrInUse(expose bool) (string, bool) {
	addr := envconfig.Host().Host
	if expose {
		if _, port, err := net.SplitHostPort(addr); err == nil {
			addr = net.JoinHostPort("0.0.0.0", port)
		}
	}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return addr, isAddrInUse(err)
	}
	_ = ln.Close()
	return addr, false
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
	if settings.Expose {
		env["OLLAMA_HOST"] = "0.0.0.0"
	}
	if settings.Browser {
		env["OLLAMA_ORIGINS"] = "*"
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
func GetInferenceInfo(ctx context.Context) (*InferenceInfo, error) {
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
	for {
		select {
		case <-ctx.Done():
			return nil, fmt.Errorf("timeout scanning server log for inference compute details")
		default:
		}
		file, err := os.Open(serverLogPath)
		if err != nil {
			slog.Debug("failed to open server log", "log", serverLogPath, "error", err)
			time.Sleep(time.Second)
			continue
		}
		defer file.Close()
		info := &InferenceInfo{}
		scanner := bufio.NewScanner(file)
		for scanner.Scan() {
			line := scanner.Text()
			// Check for inference compute lines
			if computeMarker.MatchString(line) {
				ic := InferenceCompute{
					Library: get("library", line),
					Variant: get("variant", line),
					Compute: get("compute", line),
					Driver:  get("driver", line),
					Name:    get("name", line),
					VRAM:    get("total", line),
				}

				slog.Info("Matched", "inference compute", ic)
				info.Computes = append(info.Computes, ic)
				continue
			}
			// Check for default context length line
			if defaultCtxMarker.MatchString(line) {
				match := defaultCtxRegex.FindStringSubmatch(line)
				if len(match) > 1 {
					numCtx, err := strconv.Atoi(match[1])
					if err == nil {
						info.DefaultContextLength = numCtx
						slog.Info("Matched default context length", "default_num_ctx", numCtx)
					}
				}
				return info, nil
			}
			// If we've found compute info but hit a non-matching line, return what we have
			// This handles older server versions that don't log the default context line
			if len(info.Computes) > 0 {
				return info, nil
			}
		}
		time.Sleep(100 * time.Millisecond)
	}
}
