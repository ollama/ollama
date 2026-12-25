package cmd

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ollama/ollama/agent/tools/mcpclient"
)

type acpMCPServer struct {
	Type    string
	Name    string
	Command string
	Args    []string
	Env     []struct{ Name, Value string }
}

func openACPMCP(ctx context.Context, cwd string, servers []acpMCPServer) (*mcpclient.Servers, error) {
	var config []mcpclient.Server
	for _, cfg := range servers {
		if (cfg.Type != "" && cfg.Type != "stdio") || !filepath.IsAbs(cfg.Command) || cfg.Name == "" {
			return nil, errors.New("expected a named stdio MCP server with an absolute command")
		}
		// Only the trusted ACP client can specify a process. Never inherit the
		// agent's secrets or expose the server's stderr to the client.
		cmd := exec.Command(cfg.Command, cfg.Args...)
		cmd.Dir = cwd
		cmd.Env = []string{"PATH=" + os.Getenv("PATH")}
		for _, env := range cfg.Env {
			if env.Name == "" || strings.ContainsAny(env.Name, "=\x00") {
				return nil, errors.New("invalid MCP environment variable")
			}
			cmd.Env = append(cmd.Env, env.Name+"="+env.Value)
		}
		config = append(config, mcpclient.Server{
			Name:      cfg.Name,
			Transport: &mcp.CommandTransport{Command: cmd, TerminateDuration: time.Second},
		})
	}
	return mcpclient.Open(ctx, config)
}
