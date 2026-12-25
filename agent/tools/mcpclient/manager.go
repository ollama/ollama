package mcpclient

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"

	"github.com/ollama/ollama/agent"
)

// Manager belongs to one CLI session worker. Connections outlive individual turns.
type Manager struct {
	path      string
	override  bool
	saved     config
	temporary map[string]serverConfig
	explicit  map[string]string
	live      map[string]*connection
}

type connection struct {
	*Servers
	discovered map[string]agent.Tool
}

type ServerInfo struct {
	Name                string
	Connected, Disabled bool
	Count               int
}

func NewManager(path string) (*Manager, error) {
	m := &Manager{
		path: path, override: path != "",
		temporary: make(map[string]serverConfig), live: make(map[string]*connection),
	}
	if !m.override {
		home, err := os.UserHomeDir()
		if err != nil {
			return nil, err
		}
		m.path = filepath.Join(home, ".ollama", "mcp.json")
	}
	cfg, err := m.read()
	if err != nil {
		return nil, err
	}
	m.saved = cfg
	if m.override {
		// --mcp-config trusts only the definitions present at launch.
		m.explicit = make(map[string]string)
		for name, s := range cfg.Servers {
			m.explicit[name] = fingerprint(s)
		}
	}
	return m, nil
}

func (m *Manager) read() (config, error) {
	c, err := readConfig(m.path)
	if !m.override && errors.Is(err, os.ErrNotExist) {
		return config{Servers: map[string]serverConfig{}}, nil
	}
	return c, err
}

func (m *Manager) trustPath() string { return filepath.Join(filepath.Dir(m.path), "mcp-trust.json") }

func fingerprint(s serverConfig) string {
	s.Disabled = false
	b, _ := json.Marshal(s)
	return fmt.Sprintf("%x", sha256.Sum256(b))
}

func (m *Manager) List() []ServerInfo {
	servers := maps.Clone(m.saved.Servers)
	maps.Copy(servers, m.temporary)
	var items []ServerInfo
	for _, name := range slices.Sorted(maps.Keys(servers)) {
		item := ServerInfo{Name: name, Disabled: servers[name].Disabled}
		if conn := m.live[name]; conn != nil {
			item.Connected = true
			item.Count = len(conn.Tools)
		}
		items = append(items, item)
	}
	return items
}

func (m *Manager) Close() {
	for _, conn := range m.live {
		conn.Close()
	}
	clear(m.live)
}

func (m *Manager) config(name string) (serverConfig, bool) {
	if s, ok := m.temporary[name]; ok {
		return s, true
	}
	s, ok := m.saved.Servers[name]
	return s, ok
}

func saveJSON(path string, value any) error {
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".mcp-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, err = f.Write(append(data, '\n'))
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(f.Name(), path)
}

func (m *Manager) save(name string, s serverConfig, remove bool) error {
	if m.override {
		return errors.New("--mcp-config is read-only")
	}
	current, err := m.read()
	if err != nil {
		return err
	}
	if !reflect.DeepEqual(current, m.saved) {
		return errors.New("MCP configuration changed. Reload it before making changes")
	}
	if remove {
		delete(current.Servers, name)
	} else {
		current.Servers[name] = s
	}
	if err := saveJSON(m.path, current); err != nil {
		return err
	}
	m.saved = current
	return nil
}

// Read trust at connection time. Another session may have revoked it.
func (m *Manager) trust() (map[string]string, error) {
	if m.override {
		return m.explicit, nil
	}
	trust := make(map[string]string)
	data, err := os.ReadFile(m.trustPath())
	if errors.Is(err, os.ErrNotExist) {
		return trust, nil
	}
	if err != nil {
		return nil, err
	}
	if json.Unmarshal(data, &trust) != nil || trust == nil {
		return nil, errors.New("invalid MCP trust file")
	}
	return trust, nil
}

func (m *Manager) remember(changes map[string]string) error {
	if m.override || len(changes) == 0 {
		return nil
	}
	trust, err := m.trust()
	if err != nil {
		return err
	}
	for name, hash := range changes {
		if hash == "" {
			delete(trust, name)
		} else {
			trust[name] = hash
		}
	}
	return saveJSON(m.trustPath(), trust)
}

type commands struct {
	*Manager
	human    agent.ApprovalPrompter
	declined map[string]bool
}

func (c *commands) confirm(ctx context.Context, id, action, name string, s serverConfig, remember bool) (bool, error) {
	if c.human == nil {
		return false, errors.New("MCP configuration and new server connections require interactive confirmation")
	}
	if c.declined[name] {
		return false, fmt.Errorf("permission denied for MCP server %s", name)
	}
	args := map[string]any{"server": name}
	if s.Command != "" {
		args["command"] = s.Command
		if len(s.Args) > 0 {
			args["args"] = s.Args
		}
	} else if u, err := url.Parse(s.URL); err == nil {
		args["endpoint"] = u.Scheme + "://" + u.Host
	}
	if len(s.Env) > 0 {
		args["environment keys"] = slices.Sorted(maps.Keys(s.Env))
	}
	if len(s.Headers) > 0 {
		args["header keys"] = slices.Sorted(maps.Keys(s.Headers))
	}
	var req agent.ApprovalRequest
	var scope string
	if remember && !c.override {
		scope = "mcp-trust\x00" + name + "\x00" + fingerprint(s)
	}
	req.AddToolCall(id, action, scope, args)
	result, err := c.human.PromptApproval(ctx, req)
	if err != nil {
		return false, err
	}
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if result.Decision == agent.ApproveOnce {
		return false, nil
	}
	if scopes, ok := result.Decision.(agent.ApproveScopes); ok && scope != "" && len(scopes) == 1 && scopes[0] == scope {
		return true, nil
	}
	c.declined[name] = true
	return false, fmt.Errorf("permission denied for MCP server %s", name)
}

func (c *commands) open(ctx context.Context, id, name string, s serverConfig, adding bool) (*connection, bool, error) {
	if s.Disabled {
		return nil, false, fmt.Errorf("MCP server %s is disabled", name)
	}
	if !c.override && s.Command != "" && !filepath.IsAbs(s.Command) {
		return nil, false, errors.New("use an absolute executable path for a persistent MCP server")
	}
	transport, err := s.transport()
	if err != nil {
		return nil, false, err
	}
	trust, err := c.trust()
	if err != nil {
		return nil, false, err
	}
	var remember bool
	if adding || trust[name] != fingerprint(s) {
		remember, err = c.confirm(ctx, id, "Connect MCP server", name, s, true)
		if err != nil {
			return nil, false, err
		}
	}
	servers, err := Open(ctx, []Server{{Name: name, Transport: transport}})
	if err != nil {
		return nil, false, err
	}
	return &connection{servers, make(map[string]agent.Tool)}, remember, nil
}

func (c *commands) connect(ctx context.Context, id, name string) (*connection, error) {
	if live := c.live[name]; live != nil {
		return live, nil
	}
	s, ok := c.config(name)
	if !ok {
		return nil, fmt.Errorf("unknown MCP server %q", name)
	}
	return c.replace(ctx, id, name, s, false)
}

func (c *commands) replace(ctx context.Context, id, name string, s serverConfig, adding bool) (*connection, error) {
	conn, remember, err := c.open(ctx, id, name, s, adding)
	if err != nil {
		return nil, err
	}
	if remember {
		if _, temp := c.temporary[name]; adding || temp {
			if err := c.save(name, s, false); err != nil {
				conn.Close()
				return nil, err
			}
			delete(c.temporary, name)
		}
		if err := c.remember(map[string]string{name: fingerprint(s)}); err != nil {
			conn.Close()
			return nil, err
		}
	} else if adding {
		c.temporary[name] = s
	}
	if old := c.live[name]; old != nil {
		old.Close()
	}
	c.live[name] = conn
	return conn, nil
}

// Swap only after all replacements have connected. Inactive servers stay lazy.
func (c *commands) reload(ctx context.Context, id string) error {
	cfg, err := c.read()
	if err != nil {
		return err
	}
	next := make(map[string]*connection)
	changes := make(map[string]string)
	defer func() {
		for _, conn := range next {
			conn.Close()
		}
	}()
	for _, name := range slices.Sorted(maps.Keys(c.live)) {
		if _, temp := c.temporary[name]; temp {
			continue
		}
		s, ok := cfg.Servers[name]
		if !ok || s.Disabled {
			continue
		}
		replacement, remember, err := c.open(ctx, id, name, s, false)
		if err != nil {
			return err
		}
		next[name] = replacement
		if remember {
			changes[name] = fingerprint(s)
		}
	}
	if err := c.remember(changes); err != nil {
		return err
	}
	for name, old := range c.live {
		if _, temp := c.temporary[name]; !temp {
			old.Close()
			delete(c.live, name)
		}
	}
	maps.Copy(c.live, next)
	next = nil
	c.saved = cfg
	return nil
}

func (c *commands) change(ctx context.Context, id, action, name string, args []string) (string, error) {
	s, exists := c.config(name)
	_, temp := c.temporary[name]
	if c.override && action != "reconnect" {
		return "", errors.New("--mcp-config is read-only")
	}
	if action == "add" {
		if exists {
			return "", fmt.Errorf("server %s already exists", name)
		}
		switch {
		case len(args) == 2 && args[0] == "--url":
			u, err := url.Parse(args[1])
			if err != nil || u.RawQuery != "" {
				return "", errors.New("use a server URL without credentials or query parameters")
			}
			s.URL = args[1]
		case len(args) >= 2 && args[0] == "--command":
			s.Command = args[1]
			s.Args = args[2:]
		default:
			return "", errors.New("provide --url URL or --command /absolute/path [args]")
		}
		if _, err := c.replace(ctx, id, name, s, true); err != nil {
			return "", err
		}
		return "Connected to " + name, nil
	}
	if !exists {
		return "", fmt.Errorf("unknown MCP server %q", name)
	}
	if action == "reconnect" {
		if _, err := c.replace(ctx, id, name, s, false); err != nil {
			return "", err
		}
		return "Reconnected to " + name, nil
	}
	verb := strings.ToUpper(action[:1]) + action[1:]
	if _, err := c.confirm(ctx, id, verb+" MCP server", name, s, false); err != nil {
		return "", err
	}
	s.Disabled = action == "disable"
	if temp {
		if action == "remove" {
			delete(c.temporary, name)
		} else {
			c.temporary[name] = s
		}
	} else if err := c.save(name, s, action == "remove"); err != nil {
		return "", err
	}
	if old := c.live[name]; old != nil {
		old.Close()
		delete(c.live, name)
	}
	if action == "remove" && !temp {
		if err := c.remember(map[string]string{name: ""}); err != nil {
			return "", err
		}
	}
	return verb + "d " + name, nil
}

func (m *Manager) ReadOnly() bool { return m.override }

func (m *Manager) Browse(ctx context.Context, name string, human agent.ApprovalPrompter) (string, error) {
	c := commands{Manager: m, human: human, declined: make(map[string]bool)}
	conn, err := c.connect(ctx, "", name)
	if err != nil {
		return "", err
	}
	var lines []string
	for _, t := range conn.Tools {
		lines = append(lines, strings.TrimPrefix(t.Name(), "mcp__"+name+"__")+"  "+strings.Join(strings.Fields(t.Description()), " "))
	}
	if len(lines) == 0 {
		return "No tools available", nil
	}
	return strings.Join(lines, "\n"), nil
}

// Advertise server names only. Connecting or searching cannot change this prefix.
func (m *Manager) SystemContext() string {
	var names []string
	for _, s := range m.List() {
		if s.Disabled {
			continue
		}
		if len(names) >= 6 {
			names = append(names, "…")
			break
		}
		names = append(names, s.Name)
	}
	if len(names) == 0 {
		return ""
	}
	return "\n\nConfigured MCP servers: " + strings.Join(names, ", ") + ". Use the setup-mcp skill to search and call their tools."
}
