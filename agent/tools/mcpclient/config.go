package mcpclient

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

type serverConfig struct {
	Disabled bool              `json:"disabled,omitempty"`
	Type     string            `json:"type,omitempty"`
	Command  string            `json:"command,omitempty"`
	Args     []string          `json:"args,omitempty"`
	Env      map[string]string `json:"env,omitempty"`
	URL      string            `json:"url,omitempty"`
	Headers  map[string]string `json:"headers,omitempty"`
}

var (
	serverName = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}$`)
	variable   = regexp.MustCompile(`\$\{[a-zA-Z_][a-zA-Z0-9_]*\}`)
)

type config struct {
	Servers map[string]serverConfig `json:"mcpServers"`
}

func readConfig(path string) (config, error) {
	var c config
	data, err := os.ReadFile(path)
	if err != nil {
		return c, err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if dec.Decode(&c) != nil || dec.Decode(new(any)) != io.EOF || c.Servers == nil {
		return config{}, errors.New("invalid MCP config: expected a JSON object with an mcpServers map")
	}
	for name, s := range c.Servers {
		if !validName(name) {
			return config{}, fmt.Errorf("invalid MCP server name %q: use a short identifier such as my-server", name)
		}
		if (s.Command == "") == (s.URL == "") {
			return config{}, fmt.Errorf("MCP server %q: specify either command or url", name)
		}
	}
	return c, nil
}

func validName(name string) bool {
	return serverName.MatchString(name) && !strings.Contains(name, "__") && !strings.HasSuffix(name, "_")
}

func OpenFile(ctx context.Context, path string) (*Servers, error) {
	cfg, err := readConfig(path)
	if err != nil {
		return nil, err
	}
	if len(cfg.Servers) == 0 {
		return nil, errors.New("invalid MCP config: expected a non-empty mcpServers map")
	}
	var servers []Server
	for _, name := range slices.Sorted(maps.Keys(cfg.Servers)) {
		s := cfg.Servers[name]
		if s.Disabled {
			continue
		}
		transport, err := s.transport()
		if err != nil {
			return nil, fmt.Errorf("MCP server %q: %w", name, err)
		}
		servers = append(servers, Server{Name: name, Transport: transport})
	}
	return Open(ctx, servers)
}

func expand(value string) (string, error) {
	var err error
	expanded := variable.ReplaceAllStringFunc(value, func(ref string) string {
		name := ref[2 : len(ref)-1]
		v, ok := os.LookupEnv(name)
		if !ok {
			err = fmt.Errorf("environment variable %s is not set", name)
		}
		return v
	})
	return expanded, err
}

func (s serverConfig) transport() (mcp.Transport, error) {
	if (s.Command == "") == (s.URL == "") {
		return nil, errors.New("specify either command or url")
	}
	if s.Command != "" {
		if s.Type != "" && s.Type != "stdio" || len(s.Headers) > 0 {
			return nil, errors.New("stdio servers take command, args and env")
		}
		cmd := exec.Command(s.Command, s.Args...)
		// Do not pass through unrelated tokens or the parent's Ollama credentials.
		cmd.Env = []string{}
		for _, key := range []string{"HOME", "PATH", "USER", "LANG", "TMPDIR", "TEMP", "USERPROFILE", "SystemRoot"} {
			if value, ok := os.LookupEnv(key); ok {
				cmd.Env = append(cmd.Env, key+"="+value)
			}
		}
		for key, value := range s.Env {
			if key == "" || strings.ContainsAny(key, "=\x00") {
				return nil, errors.New("invalid environment variable name")
			}
			expanded, err := expand(value)
			if err != nil {
				return nil, err
			}
			cmd.Env = append(cmd.Env, key+"="+expanded)
		}
		return &mcp.CommandTransport{Command: cmd, TerminateDuration: time.Second}, nil
	}
	if s.Type != "" && s.Type != "http" && s.Type != "streamable-http" || len(s.Args) > 0 || len(s.Env) > 0 {
		return nil, errors.New("HTTP servers take url and headers")
	}
	u, err := url.Parse(s.URL)
	if err != nil || u.Hostname() == "" || u.User != nil || u.Fragment != "" {
		return nil, errors.New("invalid MCP endpoint, use headers for credentials")
	}
	local := u.Hostname() == "localhost" || net.ParseIP(u.Hostname()).IsLoopback()
	if u.Scheme != "https" && !(local && u.Scheme == "http") {
		return nil, errors.New("use HTTPS or a loopback HTTP endpoint")
	}
	h := make(headers)
	for key, value := range s.Headers {
		h[key], err = expand(value)
		if err != nil {
			return nil, err
		}
	}
	return &mcp.StreamableClientTransport{
		Endpoint: s.URL, DisableStandaloneSSE: true, MaxRetries: -1,
		HTTPClient: &http.Client{
			Transport:     h,
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
	}, nil
}

type headers map[string]string

func (h headers) RoundTrip(req *http.Request) (*http.Response, error) {
	req = req.Clone(req.Context())
	for key, value := range h {
		req.Header.Set(key, value)
	}
	return http.DefaultTransport.RoundTrip(req)
}
