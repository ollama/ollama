//go:build linux

package tray

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
)

// ServiceSettings are the server settings that can be applied through a
// systemd user service drop-in.
type ServiceSettings struct {
	Expose        bool
	Browser       bool
	Models        string
	ContextLength int
	CloudDisabled bool
}

var (
	// ErrSystemManaged means the server is managed by the system-wide service
	// and cannot be changed without elevated privileges.
	ErrSystemManaged = errors.New("Ollama is managed by the system service")
	// ErrUnmanaged means no user systemd service is available to configure.
	ErrUnmanaged = errors.New("no Ollama user service is available")
)

const (
	unitName = "ollama.service"
)

type serviceInfo struct {
	userSystemd   bool
	userUnit      bool
	userActive    bool
	userMatch     bool
	systemUnit    bool
	systemActive  bool
	systemMatch   bool
	systemEnabled bool
}

func userSystemdAvailable(ctx context.Context) bool {
	if os.Getenv("XDG_RUNTIME_DIR") == "" {
		return false
	}
	if fi, err := os.Stat("/run/systemd/system"); err != nil || !fi.IsDir() {
		return false
	}
	if _, err := exec.LookPath("systemctl"); err != nil {
		return false
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	return exec.CommandContext(ctx, "systemctl", "--user", "show-environment").Run() == nil
}

func (m *Manager) detectService(ctx context.Context) serviceInfo {
	info := serviceInfo{userSystemd: m.userSystemd}
	if m.userSystemd {
		u := unitState(ctx, true)
		info.userUnit = u.exists()
		info.userActive = u.active()
		info.userMatch = u.hostKnown && endpointMatches(m.endpoint, u.host)
	}
	s := unitState(ctx, false)
	info.systemUnit = s.exists()
	info.systemActive = s.active()
	info.systemMatch = s.hostKnown && endpointMatches(m.endpoint, s.host)
	info.systemEnabled = s.enabled()
	return info
}

type unitInfo struct {
	loadState     string
	activeState   string
	unitFileState string
	environment   string
	values        map[string]string
	host          string
	hostKnown     bool
}

func (u unitInfo) exists() bool {
	return u.loadState != "" && u.loadState != "not-found" && u.loadState != "masked"
}

func (u unitInfo) active() bool {
	switch u.activeState {
	case "active", "activating", "reloading":
		return true
	}
	return false
}

func (u unitInfo) enabled() bool {
	return u.unitFileState == "enabled" || u.unitFileState == "enabled-runtime"
}

// unitState returns the systemd state of the ollama unit.
func unitState(ctx context.Context, user bool) unitInfo {
	// systemctl prints properties in its own order regardless of the order in
	// -p, so parse them by name instead of by line position.
	args := []string{
		"show", unitName,
		"-p", "LoadState",
		"-p", "ActiveState",
		"-p", "UnitFileState",
		"-p", "Environment",
		"-p", "EnvironmentFiles",
	}
	if user {
		args = append([]string{"--user"}, args...)
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "systemctl", args...).Output()
	if err != nil {
		return unitInfo{}
	}
	info := unitInfo{}
	environmentFiles := ""
	for _, line := range strings.Split(strings.TrimRight(string(out), "\n"), "\n") {
		key, value, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		switch key {
		case "LoadState":
			info.loadState = value
		case "ActiveState":
			info.activeState = value
		case "UnitFileState":
			info.unitFileState = value
		case "Environment":
			info.environment = value
		case "EnvironmentFiles":
			environmentFiles += value + " "
		}
	}
	// EnvironmentFile assignments are part of the effective service environment
	// and override inline Environment= values, as systemd does.
	values := parseEnvironment(info.environment)
	known := true
	for _, file := range parseEnvironmentFiles(environmentFiles) {
		path := strings.TrimPrefix(file.path, "-")
		paths := []string{path}
		if strings.ContainsAny(path, "*?[") {
			matches, err := filepath.Glob(path)
			if err != nil {
				if !file.ignore {
					known = false
				}
				continue
			}
			paths = matches
			if len(matches) == 0 && !file.ignore {
				known = false
			}
		}
		for _, p := range paths {
			data, err := os.ReadFile(p)
			if err != nil {
				// The file may define the effective host; without it the unit
				// cannot be matched safely unless systemd was told to ignore it.
				if !file.ignore {
					known = false
				}
				continue
			}
			for key, value := range parseEnvironmentFile(data) {
				values[key] = value
			}
		}
	}
	info.values = values
	info.hostKnown = known
	info.host = values["OLLAMA_HOST"]
	if info.host == "" {
		info.host = "127.0.0.1:11434"
	}
	return info
}

// parseEnvironmentFile reads a systemd EnvironmentFile: KEY=VALUE lines with
// optional quoting and backslash continuations.
func parseEnvironmentFile(data []byte) map[string]string {
	values := make(map[string]string)
	lines := strings.Split(string(data), "\n")
	for i := 0; i < len(lines); i++ {
		line := strings.TrimSpace(lines[i])
		for strings.HasSuffix(line, "\\") && i+1 < len(lines) {
			i++
			line = strings.TrimSuffix(line, "\\") + strings.TrimSpace(lines[i])
		}
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, ";") {
			continue
		}
		key, value, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		key = strings.TrimSpace(key)
		value = strings.TrimSpace(value)
		if len(value) >= 2 && value[0] == '"' && value[len(value)-1] == '"' {
			value = unquoteSystemd(value[1 : len(value)-1])
		}
		if key != "" {
			values[key] = value
		}
	}
	return values
}

var environmentFileEntry = regexp.MustCompile(`(.+?)\s*\(ignore_errors=(yes|no)\)`)

type environmentFile struct {
	path   string
	ignore bool
}

// parseEnvironmentFiles extracts paths from the systemd EnvironmentFiles
// property, which renders each entry as "/path (ignore_errors=no)".
func parseEnvironmentFiles(value string) []environmentFile {
	var files []environmentFile
	for _, match := range environmentFileEntry.FindAllStringSubmatch(value, -1) {
		files = append(files, environmentFile{path: strings.TrimSpace(match[1]), ignore: match[2] == "yes"})
	}
	return files
}

// splitEnvironment splits a systemd Environment= value into assignments. systemd
// quotes a whole assignment when it contains spaces, for example
// `"OLLAMA_MODELS=/mnt/My Models" OLLAMA_ORIGINS=*`, and may also quote only the
// value (`OLLAMA_MODELS="/mnt/My Models"`). Both forms are unquoted here.
func splitEnvironment(env string) []string {
	var (
		tokens  []string
		current strings.Builder
		started bool
	)
	flush := func() {
		if started {
			tokens = append(tokens, current.String())
			current.Reset()
			started = false
		}
	}
	for i := 0; i < len(env); i++ {
		switch c := env[i]; {
		case c == ' ' || c == '\t' || c == '\n':
			flush()
		case c == '"':
			started = true
			var raw strings.Builder
			j := i + 1
			for j < len(env) && env[j] != '"' {
				if env[j] == '\\' && j+1 < len(env) {
					raw.WriteByte(env[j])
					j++
				}
				raw.WriteByte(env[j])
				j++
			}
			current.WriteString(unquoteSystemd(raw.String()))
			if j < len(env) {
				j++ // closing quote
			}
			i = j - 1
		default:
			started = true
			current.WriteByte(c)
		}
	}
	flush()
	return tokens
}

// unquoteSystemd decodes the escapes systemd accepts inside a quoted unit
// value. Go's strconv.Unquote rejects some of them, notably \$ and backticks.
func unquoteSystemd(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		if s[i] != '\\' || i+1 >= len(s) {
			b.WriteByte(s[i])
			continue
		}
		i++
		switch s[i] {
		case '"', '\\', '`', '$', '\'':
			b.WriteByte(s[i])
		case 'n':
			b.WriteByte('\n')
		case 't':
			b.WriteByte('\t')
		case 'r':
			b.WriteByte('\r')
		default:
			b.WriteByte('\\')
			b.WriteByte(s[i])
		}
	}
	return b.String()
}

func parseEnvironment(env string) map[string]string {
	values := make(map[string]string)
	for _, token := range splitEnvironment(env) {
		key, value, ok := strings.Cut(token, "=")
		if !ok || key == "" {
			continue
		}
		values[key] = value
	}
	return values
}

func hostFromEnvironment(env string) string {
	if value, ok := parseEnvironment(env)["OLLAMA_HOST"]; ok {
		return value
	}
	return "127.0.0.1:11434"
}

// ServiceEnvironment returns the environment of the service that matches the
// configured endpoint. It prefers the user service, then the system service,
// and also returns a matching disabled system unit so the app can adopt its
// model path when it runs its own child process.
func (m *Manager) ServiceEnvironment(ctx context.Context) (map[string]string, Mode) {
	if !isLocalEndpoint(m.endpoint) {
		return nil, ModeNone
	}
	svc := m.detectService(ctx)
	if m.userSystemd && svc.userUnit && svc.userMatch {
		if u := unitState(ctx, true); u.hostKnown {
			return u.values, ModeUser
		}
	}
	if svc.systemUnit && svc.systemMatch {
		if u := unitState(ctx, false); u.hostKnown {
			return u.values, ModeSystem
		}
	}
	return nil, ModeNone
}

func (m *Manager) userUnitExists(ctx context.Context) bool {
	if !m.userSystemd {
		return false
	}
	return unitState(ctx, true).exists()
}

func (m *Manager) systemUnitExists(ctx context.Context) bool {
	return unitState(ctx, false).exists()
}

func (m *Manager) systemUnitEnabled(ctx context.Context) bool {
	return unitState(ctx, false).enabled()
}

func (m *Manager) userUnitMatches(ctx context.Context) bool {
	if !m.userSystemd {
		return false
	}
	return endpointMatches(m.endpoint, unitState(ctx, true).host)
}

func (m *Manager) systemUnitMatches(ctx context.Context) bool {
	return endpointMatches(m.endpoint, unitState(ctx, false).host)
}

// Start starts the managed server, either the app child or the user service.
func (m *Manager) Start(ctx context.Context) error {
	m.serviceMu.Lock()
	defer m.serviceMu.Unlock()
	mode, canManage := m.currentMode(ctx)
	if !canManage {
		return errors.New("Ollama cannot be started from the app")
	}
	switch mode {
	case ModeApp:
		if m.appServer == nil {
			return ErrUnmanaged
		}
		return m.appServer.Start(ctx)
	case ModeUser:
		return m.startUserService(ctx)
	case ModeNone:
		if m.userSystemd {
			return m.startUserService(ctx)
		}
		return errors.New("no Ollama user service is available")
	default:
		return errors.New("Ollama is not managed by the app or a user service")
	}
}

func (m *Manager) startUserService(ctx context.Context) error {
	if !m.userSystemd {
		return errors.New("systemd user services are not available")
	}
	if m.systemUnitExists(ctx) && m.systemUnitMatches(ctx) && !m.userUnitExists(ctx) {
		// A disabled, inactive system unit does not own the endpoint; the user
		// service may replace it.
		system := unitState(ctx, false)
		if system.active() || system.enabled() {
			return errors.New("Ollama is managed by the system service; run: sudo systemctl start ollama")
		}
	}
	if m.userUnitExists(ctx) && !m.userUnitMatches(ctx) {
		return errors.New("the Ollama user service is configured for a different endpoint")
	}
	if m.systemUnitExists(ctx) && !m.systemUnitMatches(ctx) && !m.userUnitExists(ctx) {
		return errors.New("an Ollama system service exists for a different endpoint; refusing to install a conflicting user service")
	}
	created, err := m.ensureUserUnit()
	if err != nil {
		return err
	}
	if created {
		if err := m.systemctl(ctx, "daemon-reload"); err != nil {
			return err
		}
		if err := m.systemctl(ctx, "enable", "--now", unitName); err != nil {
			return err
		}
	} else {
		if err := m.systemctl(ctx, "start", unitName); err != nil {
			return err
		}
	}
	return m.waitUnit(ctx, true, 30*time.Second)
}

// Stop stops the managed server.
func (m *Manager) Stop(ctx context.Context) error {
	m.serviceMu.Lock()
	defer m.serviceMu.Unlock()
	mode, canManage := m.currentMode(ctx)
	if !canManage {
		return errors.New("Ollama cannot be stopped from the app")
	}
	switch mode {
	case ModeApp:
		if m.appServer == nil {
			return ErrUnmanaged
		}
		return m.appServer.Stop(ctx)
	case ModeUser:
		return m.stopUserService(ctx)
	default:
		return errors.New("Ollama is not managed by the app or a user service")
	}
}

func (m *Manager) stopUserService(ctx context.Context) error {
	if !m.userSystemd {
		return errors.New("systemd user services are not available")
	}
	if !m.userUnitExists(ctx) {
		if m.systemUnitExists(ctx) {
			return errors.New("Ollama is managed by the system service; run: sudo systemctl stop ollama")
		}
		return errors.New("no Ollama user service is installed")
	}
	if !m.userUnitMatches(ctx) {
		return errors.New("the Ollama user service is configured for a different endpoint")
	}
	if err := m.systemctl(ctx, "stop", unitName); err != nil {
		return err
	}
	return m.waitUnit(ctx, false, 15*time.Second)
}

// Restart restarts the managed server.
func (m *Manager) Restart(ctx context.Context) error {
	m.serviceMu.Lock()
	defer m.serviceMu.Unlock()
	mode, canManage := m.currentMode(ctx)
	if !canManage {
		return errors.New("Ollama cannot be restarted from the app")
	}
	switch mode {
	case ModeApp:
		if m.appServer == nil {
			return ErrUnmanaged
		}
		return m.appServer.Restart(ctx)
	case ModeUser:
		return m.restartUserService(ctx)
	default:
		return errors.New("Ollama is not managed by the app or a user service")
	}
}

func (m *Manager) restartUserService(ctx context.Context) error {
	if !m.userSystemd {
		return errors.New("systemd user services are not available")
	}
	if !m.userUnitExists(ctx) {
		if m.systemUnitExists(ctx) {
			return errors.New("Ollama is managed by the system service; run: sudo systemctl restart ollama")
		}
		return errors.New("no Ollama user service is installed")
	}
	if !m.userUnitMatches(ctx) {
		return errors.New("the Ollama user service is configured for a different endpoint")
	}
	if err := m.systemctl(ctx, "restart", unitName); err != nil {
		return err
	}
	return m.waitUnit(ctx, true, 30*time.Second)
}

// ApplySettings applies the desktop settings to the managed server.
func (m *Manager) ApplySettings(ctx context.Context, settings ServiceSettings) error {
	m.serviceMu.Lock()
	defer m.serviceMu.Unlock()
	mode, _ := m.currentMode(ctx)
	switch mode {
	case ModeApp:
		if m.appServer == nil {
			return ErrUnmanaged
		}
		return m.appServer.Restart(ctx)
	case ModeUser:
		return m.applyUserSettings(ctx, settings)
	case ModeSystem:
		return ErrSystemManaged
	default:
		return ErrUnmanaged
	}
}

func (m *Manager) applyUserSettings(ctx context.Context, settings ServiceSettings) error {
	if !m.userSystemd {
		return ErrUnmanaged
	}
	if m.systemUnitExists(ctx) && m.systemUnitMatches(ctx) && !m.userUnitExists(ctx) {
		return ErrSystemManaged
	}
	if m.userUnitExists(ctx) && !m.userUnitMatches(ctx) {
		return errors.New("the Ollama user service is configured for a different endpoint")
	}
	if m.systemUnitExists(ctx) && !m.systemUnitMatches(ctx) && !m.userUnitExists(ctx) {
		return errors.New("an Ollama system service exists for a different endpoint; refusing to install a conflicting user service")
	}

	created, err := m.ensureUserUnit()
	if err != nil {
		return err
	}
	if !created && !m.userUnitMatches(ctx) {
		return errors.New("the Ollama user service is configured for a different endpoint")
	}
	if err := m.writeSettingsDropIn(settings); err != nil {
		return err
	}
	if err := m.systemctl(ctx, "daemon-reload"); err != nil {
		return err
	}
	if created {
		if err := m.systemctl(ctx, "enable", "--now", unitName); err != nil {
			return err
		}
	} else {
		if err := m.systemctl(ctx, "restart", unitName); err != nil {
			return err
		}
	}
	return m.waitUnit(ctx, true, 30*time.Second)
}

// InstallUserService stops the app-managed server and installs a user service.
func (m *Manager) InstallUserService(ctx context.Context, settings ServiceSettings) error {
	m.serviceMu.Lock()
	defer m.serviceMu.Unlock()
	if !m.userSystemd {
		return ErrUnmanaged
	}
	if m.systemUnitExists(ctx) && m.systemUnitMatches(ctx) && m.systemUnitEnabled(ctx) {
		return ErrSystemManaged
	}
	if m.userUnitExists(ctx) && !m.userUnitMatches(ctx) {
		return errors.New("the Ollama user service is configured for a different endpoint")
	}
	// Prepare the unit and its drop-in while the app-managed server keeps
	// running, so a write failure leaves inference available.
	created, err := m.ensureUserUnit()
	if err != nil {
		return err
	}
	if !created && !m.userUnitMatches(ctx) {
		return errors.New("the Ollama user service is configured for a different endpoint")
	}
	if err := m.writeSettingsDropIn(settings); err != nil {
		m.removeUnitFiles(created)
		return err
	}
	if err := m.systemctl(ctx, "daemon-reload"); err != nil {
		m.removeUnitFiles(created)
		return err
	}

	running := m.appServer != nil && m.appServer.Running()
	if running {
		if err := m.appServer.Stop(ctx); err != nil {
			m.removeUnitFiles(created)
			return err
		}
	}

	if created {
		err = m.systemctl(ctx, "enable", "--now", unitName)
	} else {
		err = m.systemctl(ctx, "restart", unitName)
	}
	if err != nil {
		m.removeUnitFiles(created)
		if running {
			if startErr := m.appServer.Start(ctx); startErr != nil {
				slog.Warn("could not restart the app-managed server after a failed install", "error", startErr)
			}
		}
		return err
	}
	if err := m.waitUnit(ctx, true, 30*time.Second); err != nil {
		return err
	}
	// Make sure the successor actually serves the endpoint the app talks to,
	// not just that systemd considers the unit active.
	return m.waitEndpoint(ctx, 15*time.Second)
}

func (m *Manager) waitEndpoint(ctx context.Context, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	for {
		if err := m.client.Heartbeat(ctx); err == nil {
			return nil
		}
		if time.Now().After(deadline) {
			return errors.New("the ollama service did not answer on the configured endpoint")
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(200 * time.Millisecond):
		}
	}
}

// removeUnitFiles removes the unit and drop-in created by a failed install.
// Files that existed before are left in place.
func (m *Manager) removeUnitFiles(created bool) {
	if !created {
		return
	}
	configDir, err := os.UserConfigDir()
	if err != nil {
		return
	}
	paths := []string{
		filepath.Join(configDir, "systemd", "user", unitName),
		filepath.Join(configDir, "systemd", "user", unitName+".d", "ollama-app.conf"),
	}
	for _, path := range paths {
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			slog.Warn("could not remove a partially installed unit file", "file", path, "error", err)
		}
	}
	if err := m.systemctl(context.Background(), "daemon-reload"); err != nil {
		slog.Warn("could not reload systemd after a failed install", "error", err)
	}
}

func (m *Manager) writeSettingsDropIn(settings ServiceSettings) error {
	configDir, err := os.UserConfigDir()
	if err != nil {
		return fmt.Errorf("find config directory: %w", err)
	}
	path := filepath.Join(configDir, "systemd", "user", unitName+".d", "ollama-app.conf")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	if home, err := os.UserHomeDir(); err == nil {
		if err := os.MkdirAll(filepath.Join(home, ".ollama", "logs"), 0o755); err != nil {
			return err
		}
	}

	var b strings.Builder
	b.WriteString("# Generated by Ollama. Do not edit.\n")
	b.WriteString("[Service]\n")
	b.WriteString("StandardOutput=append:%h/.ollama/logs/server.log\n")
	b.WriteString("StandardError=append:%h/.ollama/logs/server.log\n")
	if settings.Expose {
		host := "0.0.0.0"
		if ip := net.ParseIP(m.endpoint.Hostname()); ip != nil && ip.To4() == nil {
			host = "::"
		}
		if port := m.endpoint.Port(); port != "" {
			host = net.JoinHostPort(host, port)
		}
		fmt.Fprintf(&b, "Environment=%s\n", systemdQuote("OLLAMA_HOST="+host))
	} else if m.endpoint.Host != "" {
		fmt.Fprintf(&b, "Environment=%s\n", systemdQuote("OLLAMA_HOST="+m.endpoint.Host))
	}
	if settings.Browser {
		fmt.Fprintf(&b, "Environment=%s\n", systemdQuote("OLLAMA_ORIGINS=*"))
	}
	if settings.Models != "" {
		if err := os.MkdirAll(settings.Models, 0o755); err != nil {
			return fmt.Errorf("model path %q is not usable: %w", settings.Models, err)
		}
		fmt.Fprintf(&b, "Environment=%s\n", systemdQuote("OLLAMA_MODELS="+settings.Models))
	}
	if settings.ContextLength > 0 {
		fmt.Fprintf(&b, "Environment=%s\n", systemdQuote("OLLAMA_CONTEXT_LENGTH="+strconv.Itoa(settings.ContextLength)))
	}
	if settings.CloudDisabled {
		fmt.Fprintf(&b, "Environment=%s\n", systemdQuote("OLLAMA_NO_CLOUD=1"))
	} else {
		fmt.Fprintf(&b, "Environment=%s\n", systemdQuote("OLLAMA_NO_CLOUD=0"))
	}
	return os.WriteFile(path, []byte(b.String()), 0o644)
}

// Unload removes a model from memory without stopping the server. The mode is
// checked again so a tray action queued before the server changed hands cannot
// evict a model from a read-only or unrelated instance.
func (m *Manager) Unload(ctx context.Context, name string) error {
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	mode, canManage := m.currentMode(ctx)
	if !canManage || (mode != ModeApp && mode != ModeUser) {
		return errors.New("Ollama is not managed by the app")
	}
	if mode == ModeApp && (m.appServer == nil || !m.appServer.Serving()) {
		return errors.New("the app-managed server is not serving the endpoint")
	}
	return m.client.Generate(ctx, &api.GenerateRequest{
		Model:     name,
		KeepAlive: &api.Duration{Duration: 0},
	}, func(api.GenerateResponse) error { return nil })
}

func (m *Manager) systemctl(ctx context.Context, args ...string) error {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	full := append([]string{"--user"}, args...)
	out, err := exec.CommandContext(ctx, "systemctl", full...).CombinedOutput()
	if err != nil {
		msg := strings.TrimSpace(string(out))
		if msg == "" {
			msg = err.Error()
		}
		return fmt.Errorf("systemctl --user %s: %s", strings.Join(args, " "), msg)
	}
	return nil
}

func (m *Manager) waitUnit(ctx context.Context, wantActive bool, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	for {
		if unitState(ctx, true).active() == wantActive {
			return nil
		}
		if time.Now().After(deadline) {
			if wantActive {
				return errors.New("timed out waiting for the Ollama user service to start")
			}
			return errors.New("timed out waiting for the Ollama user service to stop")
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(250 * time.Millisecond):
		}
	}
}

func (m *Manager) ensureUserUnit() (bool, error) {
	configDir, err := os.UserConfigDir()
	if err != nil {
		return false, fmt.Errorf("find config directory: %w", err)
	}
	path := filepath.Join(configDir, "systemd", "user", unitName)
	// systemd may load the unit from any XDG unit directory; a local file is
	// not proof that no unit exists.
	if m.userUnitExists(context.Background()) {
		return false, nil
	}
	if m.execPath == "" {
		return false, errors.New("could not find the ollama binary; use --exec")
	}
	if strings.HasPrefix(m.execPath, os.TempDir()+string(filepath.Separator)) {
		return false, errors.New("the ollama binary is running from a temporary directory; use --exec with the installed ollama path")
	}
	if _, err := os.Stat(m.execPath); err != nil {
		return false, fmt.Errorf("ollama binary %q: %w", m.execPath, err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return false, err
	}
	if home, err := os.UserHomeDir(); err == nil {
		if err := os.MkdirAll(filepath.Join(home, ".ollama", "logs"), 0o755); err != nil {
			return false, err
		}
	}
	// Create exclusively so a unit written concurrently by the operator or
	// another process is never replaced.
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		if errors.Is(err, fs.ErrExist) {
			return false, nil
		}
		return false, err
	}
	if _, err := f.WriteString(m.unitFile()); err != nil {
		f.Close()
		os.Remove(path)
		return false, err
	}
	if err := f.Close(); err != nil {
		os.Remove(path)
		return false, err
	}
	return true, nil
}

func (m *Manager) unitFile() string {
	var b strings.Builder
	b.WriteString("[Unit]\n")
	b.WriteString("Description=Ollama user service\n")
	b.WriteString("After=network-online.target\n")
	b.WriteString("Wants=network-online.target\n\n")
	b.WriteString("[Service]\n")
	b.WriteString("Type=simple\n")
	b.WriteString("ExecStart=")
	b.WriteString(systemdQuote(m.execPath))
	b.WriteString(" serve\n")
	b.WriteString("Restart=on-failure\n")
	b.WriteString("RestartSec=3\n")
	b.WriteString("StandardOutput=append:%h/.ollama/logs/server.log\n")
	b.WriteString("StandardError=append:%h/.ollama/logs/server.log\n")
	if m.endpoint.Host != "" {
		b.WriteString("Environment=")
		b.WriteString(systemdQuote("OLLAMA_HOST=" + m.endpoint.Host))
		b.WriteString("\n")
	}
	if v := os.Getenv("OLLAMA_MODELS"); v != "" {
		b.WriteString("Environment=")
		b.WriteString(systemdQuote("OLLAMA_MODELS=" + v))
		b.WriteString("\n")
	}
	b.WriteString("\n[Install]\nWantedBy=default.target\n")
	return b.String()
}

func systemdQuote(s string) string {
	if s == "" {
		return `""`
	}
	if !strings.ContainsAny(s, " \t\n\"'\\%") {
		return s
	}
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '\\', '"':
			b.WriteByte('\\')
			b.WriteRune(r)
		case '\n':
			b.WriteString(`\n`)
		case '\t':
			b.WriteString(`\t`)
		case '%':
			b.WriteString("%%")
		default:
			b.WriteRune(r)
		}
	}
	b.WriteByte('"')
	return b.String()
}
