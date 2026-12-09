package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/spf13/cobra"
	"golang.org/x/term"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
	"github.com/ollama/ollama/internal/agent"
	"github.com/ollama/ollama/readline"
	"github.com/ollama/ollama/types/model"
)

var taskFlags = []string{"auto", "yolo", "review-model", "permission-mode"}

func runPermissionMode(cmd *cobra.Command, interactive bool) string {
	if mode, _ := cmd.Flags().GetString("permission-mode"); mode != "" {
		return mode
	}
	if yolo, _ := cmd.Flags().GetBool("yolo"); yolo {
		return "full"
	}
	if auto, _ := cmd.Flags().GetBool("auto"); auto {
		return "auto"
	}
	if !interactive {
		return "off"
	}
	if cmd.Flags().Changed("auto") {
		return "ask"
	}
	return "auto"
}

func inHome(dir string) bool {
	home, err := os.UserHomeDir()
	if err != nil {
		return false
	}
	a, errA := os.Stat(dir)
	b, errB := os.Stat(home)
	return errA == nil && errB == nil && os.SameFile(a, b)
}

func hasAudio(prompt string) bool {
	for _, name := range extractFileNames(prompt) {
		path := normalizeFilePath(name)
		if strings.EqualFold(filepath.Ext(path), ".wav") {
			if _, err := os.Stat(path); err == nil {
				return true
			}
		}
	}
	return false
}

func agentThinking(think *api.ThinkValue) string {
	if think == nil {
		return ""
	}
	switch think.Value {
	case true, "true":
		return "medium"
	case false, "false":
		return "off"
	default:
		return think.String()
	}
}

func useAgentSession(tty bool, opts runOptions, info *api.ShowResponse) bool {
	if !slices.Contains(info.Capabilities, model.CapabilityCompletion) || (!tty && opts.Prompt == "") {
		return false
	}
	if opts.Prompt == "" && slices.Contains(info.Capabilities, model.CapabilityAudio) && !agent.SupportsTasks(info.Capabilities) {
		return false
	}
	if opts.Think != nil && !slices.Contains([]string{"off", "minimal", "low", "medium", "high", "xhigh"}, agentThinking(opts.Think)) {
		return false
	}
	return (opts.Format == "" || opts.Format == "json") && opts.KeepAlive == nil && opts.Runner == "" &&
		len(info.Messages) == 0 && !(opts.MultiModal && hasAudio(opts.Prompt))
}

type taskTerminal struct {
	verbose                  bool
	policyReady              bool
	session                  *agent.Session
	reader                   *readline.Instance
	cloud                    bool
	hideThinking             bool
	multimodal               bool
	wordWrap                 bool
	display                  displayResponseState
	metrics                  api.Metrics
	firstToken, messageStart time.Time
}

func runAgentSession(cmd *cobra.Command, client *api.Client, opts runOptions, info *api.ShowResponse, mode string) error {
	ctx := cmd.Context()
	thinking := agentThinking(opts.Think)
	terminal := isInteractiveTerminal() && term.IsTerminal(int(os.Stderr.Fd()))
	dir, err := os.Getwd()
	if err != nil {
		return err
	}
	if terminal && mode != "off" && mode != "full" && inHome(dir) {
		ok, err := tui.RunConfirm(fmt.Sprintf("You're in your home folder, so %s could read any of your files.\nWork here anyway?", opts.Model))
		if errors.Is(err, tui.ErrCancelled) || err == nil && !ok {
			return nil
		}
		if err != nil {
			return err
		}
	}
	sessionOpts, err := agent.Prepare(ctx, client, opts.Model, info)
	if err != nil {
		return err
	}
	sessionOpts.JSON = opts.Format == "json"
	name, cloud := sessionOpts.Model, sessionOpts.Cloud
	verbose, _ := cmd.Flags().GetBool("verbose")
	sessionOpts.Verbose = verbose
	sessionOpts.NoWordWrap, _ = cmd.Flags().GetBool("nowordwrap")
	sessionOpts.Headless = !terminal
	sessionOpts.PermissionMode = mode
	sessionOpts.Thinking = thinking
	sessionOpts.HideThinking = opts.HideThinking || !cmd.Flags().Changed("think") && !verbose
	sessionOpts.ReviewModel, _ = cmd.Flags().GetString("review-model")
	if opts.Prompt == "" {
		return agent.RunInteractive(ctx, sessionOpts)
	}
	s, err := agent.Start(ctx, sessionOpts)
	if err != nil {
		return err
	}
	defer s.Close()
	t := &taskTerminal{session: s, cloud: cloud, verbose: verbose, hideThinking: sessionOpts.HideThinking, multimodal: opts.MultiModal, wordWrap: opts.WordWrap}
	if terminal {
		t.reader, err = readline.New(readline.Prompt{Prompt: ">>> ", AltPrompt: "... ", Placeholder: "Message Ollama"})
		if err != nil {
			return err
		}
		t.reader.HistoryDisable()
	}
	startup, cancel := context.WithTimeout(ctx, 90*time.Second)
	data, err := s.Request(startup, map[string]any{"type": "get_state"}, t.event)
	cancel()
	if err != nil {
		return err
	}
	if !t.policyReady {
		return errors.New("Ollama tool approval extension failed to initialize")
	}
	var state struct{ Model agent.Model }
	if err := json.Unmarshal(data, &state); err != nil {
		return err
	}
	if state.Model.Provider != "ollama" || strings.TrimSuffix(state.Model.ID, ":latest") != strings.TrimSuffix(name, ":latest") {
		return fmt.Errorf("Ollama provider could not select %s", name)
	}
	where := "local"
	if state.Model.Cloud() {
		if !cloud {
			return errors.New("cloud is disabled")
		}
		where = "cloud"
	}
	if terminal {
		fmt.Fprintf(os.Stderr, "Ollama · %s · %s · %s\n", terminalText(dir), where, terminalText(state.Model.ID))
	}
	return t.prompt(ctx, opts.Prompt)
}

func terminalText(s string) string {
	return strings.Map(func(r rune) rune {
		if r != '\n' && r != '\t' && unicode.IsControl(r) {
			return '�'
		}
		return r
	}, s)
}

func (t *taskTerminal) event(ev agent.Event) error {
	switch ev.Type {
	case "message_start":
		t.messageStart, t.firstToken = time.Now(), time.Time{}
	case "message_end":
		var msg struct {
			Role  string
			Usage struct{ Input, Output, CacheRead int }
		}
		if json.Unmarshal(ev.Message, &msg) == nil && msg.Role == "assistant" {
			t.metrics.PromptEvalCount += msg.Usage.Input + msg.Usage.CacheRead
			t.metrics.EvalCount += msg.Usage.Output
			if !t.firstToken.IsZero() && !t.messageStart.IsZero() {
				t.metrics.PromptEvalDuration += t.firstToken.Sub(t.messageStart)
				t.metrics.EvalDuration += time.Since(t.firstToken)
			}
		}
	case "message_update":
		part := ev.AssistantMessageEvent
		if t.firstToken.IsZero() && strings.HasSuffix(part.Type, "_delta") {
			t.firstToken = time.Now()
		}
		if part.Type == "text_delta" {
			displayResponse(terminalText(part.Delta), t.wordWrap, &t.display)
		}
		if part.Type == "thinking_delta" && !t.hideThinking {
			fmt.Fprint(os.Stderr, terminalText(part.Delta))
		}
	case "tool_execution_start":
		var args struct{ Path, Query, URL string }
		json.Unmarshal(ev.Args, &args)
		switch ev.ToolName {
		case "read":
			fmt.Fprintf(os.Stderr, "\nRead %s\n", terminalText(args.Path))
		case "ollama_cloud_web_search":
			fmt.Fprintf(os.Stderr, "\nWeb search · %s\n", terminalText(args.Query))
		case "ollama_cloud_web_fetch":
			fmt.Fprintf(os.Stderr, "\nWeb fetch · %s\n", terminalText(args.URL))
		}
	case "extension_ui_request":
		var msg string
		json.Unmarshal(ev.Message, &msg)
		switch ev.Method {
		case "setStatus":
			if ev.StatusKey == "ollama.cli.approval_error" {
				return errors.New(terminalText(ev.StatusText))
			}
			if ev.StatusKey == "ollama.cli.policy" && ev.StatusText == "ready" {
				t.policyReady = true
			}
		case "notify":
			fmt.Fprintln(os.Stderr, terminalText(msg))
		case "confirm":
			if t.reader == nil {
				return errors.New("tool approval required, but there is no terminal to ask")
			}
			fmt.Fprintf(os.Stderr, "\n%s\n", terminalText(msg))
			original := t.reader.Prompt
			t.reader.Prompt = &readline.Prompt{Prompt: terminalText(ev.Title) + " [y/N] "}
			answer, err := t.reader.Readline()
			t.reader.Prompt = original
			if errors.Is(err, readline.ErrInterrupt) {
				t.session.Send(map[string]string{"type": "abort"})
			}
			return t.session.Send(map[string]any{"type": "extension_ui_response", "id": ev.ID, "confirmed": err == nil && strings.EqualFold(strings.TrimSpace(answer), "y")})
		case "select", "input", "editor":
			return t.session.Send(map[string]any{"type": "extension_ui_response", "id": ev.ID, "cancelled": true})
		}
	}
	return nil
}

func (t *taskTerminal) prompt(ctx context.Context, line string) error {
	if strings.Join(strings.Fields(line), " ") == "/web on" && !t.cloud {
		return errors.New("cloud is disabled")
	}
	req := map[string]any{"type": "prompt", "message": line}
	if t.multimodal && len(extractFileNames(line)) > 0 {
		message, images, err := extractFileData(line)
		if err != nil {
			return err
		}
		var attachments []map[string]any
		for _, data := range images {
			attachments = append(attachments, map[string]any{"type": "image", "data": []byte(data), "mimeType": http.DetectContentType(data)})
		}
		if len(attachments) > 0 {
			req["message"], req["images"] = message, attachments
		}
	}
	interrupt := make(chan os.Signal, 1)
	signal.Notify(interrupt, os.Interrupt)
	stop := make(chan struct{})
	stopped := make(chan struct{})
	go func() {
		defer close(stopped)
		for {
			select {
			case <-interrupt:
				t.session.Send(map[string]string{"type": "abort"})
			case <-stop:
				return
			}
		}
	}()
	started := time.Now()
	_, err := t.session.Request(ctx, req, t.event)
	signal.Stop(interrupt)
	close(stop)
	<-stopped
	fmt.Print("\n\n")
	if t.verbose {
		t.metrics.TotalDuration = time.Since(started)
		t.metrics.Summary()
	}
	return err
}
