package agent

import (
	"bufio"
	"context"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/agentbundle"
	"github.com/ollama/ollama/internal/modelref"
)

const DefaultLocalModel = "inkling-2-mini"

//go:embed run-commands.ts policy.ts tool-output.ts auto-review.ts review-contract.json
var extensions embed.FS

//go:embed themes/*.json
var themes embed.FS

type Options struct {
	Model, Host, Thinking, System, ReviewModel string
	Cloud, Web, HideThinking                   bool
	Verbose, Headless                          bool
	NoWordWrap                                 bool
	ModelTools, JSON                           bool
	PermissionMode                             string
	serverModels                               []map[string]any
}

type Model struct {
	ID       string `json:"id"`
	Name     string `json:"name"`
	Provider string `json:"provider"`
}

func (m Model) Cloud() bool {
	return modelref.HasExplicitCloudSource(m.ID) || strings.HasPrefix(m.Name, "Cloud ·") || strings.HasPrefix(m.Name, "Cloud via server ·")
}

type Event struct {
	StatusKey, StatusText, Placeholder string
	Type                               string
	ID                                 string
	Success                            bool
	Error                              string
	Data                               json.RawMessage
	Method                             string
	Title                              string
	Message                            json.RawMessage
	ToolName                           string
	ToolCallID                         string `json:"toolCallId"`
	Args                               json.RawMessage
	Result                             json.RawMessage
	IsError                            bool
	AssistantMessageEvent              struct{ Type, Delta string }
}

type Session struct {
	cmd     *exec.Cmd
	stdin   io.WriteCloser
	events  chan Event
	done    chan struct{}
	readErr error
	cancel  context.CancelFunc
	dir     string
}

func command(ctx context.Context, opts Options, interactive bool) (*exec.Cmd, string, error) {
	bin, err := agentbundle.Executable()
	if err != nil {
		return nil, "", err
	}
	dir, err := os.MkdirTemp("", "ollama-session-")
	if err != nil {
		return nil, "", err
	}
	ready := false
	defer func() {
		if !ready {
			os.RemoveAll(dir)
		}
	}()
	if err := os.CopyFS(dir, extensions); err != nil {
		return nil, "", err
	}
	settings := map[string]any{
		"compaction":        map[string]int{"reserveTokens": 512, "keepRecentTokens": 1024},
		"defaultTools":      []string{},
		"quietStartup":      true,
		"hideThinkingBlock": opts.HideThinking,
	}
	if !includesProvider() {
		config := map[string]any{"providers": map[string]any{"ollama": map[string]any{
			"api": "openai-completions", "apiKey": "ollama", "baseUrl": strings.TrimRight(opts.Host, "/") + "/v1", "models": opts.serverModels,
		}}}
		data, err := json.Marshal(config)
		if err != nil {
			return nil, "", err
		}
		if err := os.WriteFile(filepath.Join(dir, "models.json"), data, 0600); err != nil {
			return nil, "", err
		}
	}
	if interactive {
		settings["tuiMode"] = "regular"
		if err := os.WriteFile(filepath.Join(dir, "keybindings.json"), []byte(`{"app.thinking.cycle":"alt+t"}`), 0600); err != nil {
			return nil, "", err
		}
		if err := os.CopyFS(dir, themes); err != nil {
			return nil, "", err
		}
		settings["theme"] = "ollama-light/ollama-dark"
	}
	data, err := json.Marshal(settings)
	if err != nil {
		return nil, "", err
	}
	if err := os.WriteFile(filepath.Join(dir, "settings.json"), data, 0600); err != nil {
		return nil, "", err
	}
	args := []string{"--system-prompt", "You are running in Ollama.", "--no-extensions", "--no-mcp", "--no-skills", "--no-prompt-templates", "--no-approve"}
	if opts.PermissionMode == "off" {
		args = append(args, "--no-tools", "--no-context-files")
	}
	if includesProvider() {
		path, err := installProvider(dir)
		if err != nil {
			return nil, "", err
		}
		args = append(args, "--extension", path)
	}
	args = append(args, "--no-session", "--extension", filepath.Join(dir, "policy.ts"), "--provider", "ollama", "--model", opts.Model)
	if !interactive {
		args = append(args, "--mode", "rpc")
	}
	if opts.Thinking != "" {
		args = append(args, "--thinking", opts.Thinking)
	}
	if !opts.Cloud {
		args = append(args, "--exclude-tools", "ollama_cloud_web_*")
	}
	cmd := exec.CommandContext(ctx, bin, args...)
	cmd.Env = append(os.Environ(), "OLLAMA_HOST="+opts.Host, "PI_CODING_AGENT_DIR="+dir, "OLLAMA_LAUNCH_PI=0", "OLLAMA_RUN_CLI=true", "PI_TELEMETRY=0", "PI_OFFLINE=1", "OLLAMA_TASK_NO_CLOUD=0", "OLLAMA_TASK_WEB=0", "OLLAMA_TASK_MODEL="+opts.Model)
	cmd.Env = append(cmd.Env, "OLLAMA_TASK_DEFAULT_LOCAL="+DefaultLocalModel, "OLLAMA_TASK_SOURCE_LABELS=true",
		fmt.Sprintf("OLLAMA_RUN_HEADLESS=%t", opts.Headless),
		fmt.Sprintf("OLLAMA_RUN_VERBOSE=%t", opts.Verbose), fmt.Sprintf("OLLAMA_RUN_NOHISTORY=%t", envconfig.NoHistory()), "OLLAMA_RUN_PERMISSION="+opts.PermissionMode,
		"OLLAMA_RUN_MODEL_SYSTEM="+opts.System, fmt.Sprintf("OLLAMA_RUN_NOWORDWRAP=%t", opts.NoWordWrap),
		fmt.Sprintf("OLLAMA_RUN_MODEL_TOOLS=%t", opts.ModelTools), fmt.Sprintf("OLLAMA_RUN_JSON=%t", opts.JSON),
		fmt.Sprintf("OLLAMA_RUN_STATIC_REGISTRY=%t", !includesProvider()))
	exe, err := os.Executable()
	if err != nil {
		return nil, "", err
	}
	cmd.Env = append(cmd.Env, "OLLAMA_RUN_EXECUTABLE="+exe)
	reviewer, err := reviewerOverride(opts.ReviewModel)
	if err != nil {
		return nil, "", err
	}
	cmd.Env = append(cmd.Env, "OLLAMA_TASK_REVIEW_MODEL="+reviewer)
	if !opts.Cloud {
		cmd.Env = append(cmd.Env, "OLLAMA_TASK_NO_CLOUD=1", "OLLAMA_API_KEY=")
	}
	if opts.Web {
		cmd.Env = append(cmd.Env, "OLLAMA_TASK_WEB=1")
	}
	cmd.Stderr = os.Stderr
	ready = true
	return cmd, dir, nil
}

func RunInteractive(ctx context.Context, opts Options) error {
	cmd, dir, err := command(ctx, opts, true)
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	cmd.Stdin, cmd.Stdout = os.Stdin, os.Stdout
	interrupts := make(chan os.Signal, 1)
	signal.Notify(interrupts, os.Interrupt)
	defer signal.Stop(interrupts)
	return cmd.Run()
}

func Start(parent context.Context, opts Options) (*Session, error) {
	ctx, cancel := context.WithCancel(parent)
	cmd, dir, err := command(ctx, opts, false)
	if err != nil {
		cancel()
		return nil, err
	}
	isolateProcess(cmd)
	s := &Session{cmd: cmd, dir: dir, cancel: cancel, events: make(chan Event, 8), done: make(chan struct{})}
	ready := false
	defer func() {
		if !ready {
			cancel()
			os.RemoveAll(dir)
		}
	}()
	s.stdin, err = s.cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	out, err := s.cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := s.cmd.Start(); err != nil {
		return nil, fmt.Errorf("start agent runtime: %w", err)
	}
	ready = true
	go func() {
		defer close(s.done)
		defer close(s.events)
		scan := bufio.NewScanner(out)
		scan.Buffer(make([]byte, 32*1024), 64<<20)
		for scan.Scan() {
			var ev Event
			if err := json.Unmarshal(scan.Bytes(), &ev); err != nil {
				s.readErr = fmt.Errorf("agent protocol: %w", err)
				cancel()
				break
			}
			select {
			case s.events <- ev:
			case <-ctx.Done():
				return
			}
		}
		if err := scan.Err(); err != nil {
			s.readErr = err
			cancel()
		}
	}()
	return s, nil
}

func (s *Session) Close() {
	s.stdin.Close()
	select {
	case <-s.done:
	case <-time.After(time.Second):
		s.cancel()
		<-s.done
	}
	s.cancel()
	s.cmd.Wait()
	os.RemoveAll(s.dir)
}

func (s *Session) Send(record any) error { return json.NewEncoder(s.stdin).Encode(record) }

func (s *Session) Next(ctx context.Context) (Event, error) {
	select {
	case ev, ok := <-s.events:
		if ok {
			return ev, nil
		}
		if s.readErr != nil {
			return Event{}, s.readErr
		}
		return Event{}, errors.New("agent session ended unexpectedly")
	case <-ctx.Done():
		return Event{}, ctx.Err()
	}
}

func (s *Session) Request(ctx context.Context, req map[string]any, handle func(Event) error) (json.RawMessage, error) {
	req["id"] = "active"
	if err := s.Send(req); err != nil {
		return nil, err
	}
	var result json.RawMessage
	var runErr error
	ack, settled := false, req["type"] != "prompt"
	for !ack || !settled {
		ev, err := s.Next(ctx)
		if err != nil {
			return nil, err
		}
		switch ev.Type {
		case "response":
			if ev.ID != "active" {
				continue
			}
			if !ev.Success {
				return nil, errors.New(ev.Error)
			}
			ack, result = true, ev.Data
			var d struct{ Disposition string }
			if json.Unmarshal(result, &d) == nil && d.Disposition == "handled" {
				settled = true
			}
		case "agent_settled":
			settled = true
		case "message_end":
			if err := handle(ev); err != nil {
				return nil, err
			}
			var msg struct{ Role, StopReason, ErrorMessage string }
			if json.Unmarshal(ev.Message, &msg) == nil && msg.Role == "assistant" {
				runErr = nil
				switch msg.StopReason {
				case "error":
					runErr = errors.New(msg.ErrorMessage)
				case "aborted":
					runErr = errors.New("Stopped.")
				}
			}
		default:
			if err := handle(ev); err != nil {
				return nil, err
			}
		}
	}
	return result, runErr
}
