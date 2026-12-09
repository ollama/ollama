package cmd

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/spf13/cobra"
	"golang.org/x/term"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/internal/filedata"
	"github.com/ollama/ollama/cmd/tui"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/modelref"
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
		!(opts.MultiModal && hasAudio(opts.Prompt))
}

func terminalText(s string) string {
	return strings.Map(func(r rune) rune {
		if r != '\n' && r != '\t' && unicode.IsControl(r) {
			return '�'
		}
		return r
	}, s)
}

func taskCloudAccess(ctx context.Context, client *api.Client) (enabled, signedIn bool) {
	if envconfig.NoCloud() {
		return false, false
	}
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	if status, err := client.CloudStatusExperimental(ctx); err == nil && status.Cloud.Disabled {
		return false, false
	}
	user, err := client.Whoami(ctx)
	return true, err == nil && user != nil && (user.Name != "" || user.Email != "")
}

type taskSession struct {
	// Picker refreshes outlive the slash command that started them.
	sessionCtx   context.Context
	inventory    modelInventory
	modelRefresh *modelRefresh

	client                                             *api.Client
	opts                                               runOptions
	info                                               *api.ShowResponse
	dir, override                                      string
	off, suppressThinking                              bool
	cloud, cloudEnabled, web                           bool
	toolsOff, systemOff, verbose, history, homePending bool
	allocated, window                                  int
	skills                                             *agent.SkillCatalog
	messages                                           []api.Message
	approvals                                          agent.ApprovalState
}

func runAgentSession(cmd *cobra.Command, client *api.Client, opts runOptions, info *api.ShowResponse, mode string, installed *api.ListResponse) error {
	ctx := cmd.Context()
	dir, err := os.Getwd()
	if err != nil {
		return err
	}
	terminal := isInteractiveTerminal() && term.IsTerminal(int(os.Stderr.Fd()))
	suppressThinking := opts.HideThinking
	opts.HideThinking = opts.HideThinking || !cmd.Flags().Changed("think") && !cmd.Flags().Changed("verbose")
	t := &taskSession{client: client, dir: dir, suppressThinking: suppressThinking, opts: opts, history: !envconfig.NoHistory(), homePending: inHome(dir) && mode != "off" && mode != "full"}
	t.setMode(mode)
	t.verbose, _ = cmd.Flags().GetBool("verbose")
	if t.homePending && agent.SupportsTasks(info.Capabilities) && opts.Format == "" {
		if !terminal {
			return errors.New("run from a project folder to use tools without a terminal")
		}
		ok, err := tui.RunConfirm(fmt.Sprintf("You're in your home folder, so %s could read any of your files.\nWork here anyway?", terminalText(opts.Model)))
		if errors.Is(err, tui.ErrCancelled) || err == nil && !ok {
			return nil
		}
		if err != nil {
			return err
		}
		t.homePending = false
	}
	if mode != "off" || modelref.HasExplicitCloudSource(opts.Model) || info.RemoteHost != "" {
		t.cloudEnabled, t.web = taskCloudAccess(ctx, client)
	}
	if raw, _ := cmd.Flags().GetString("review-model"); raw != "" {
		t.override, err = t.resolveReviewer(ctx, raw)
		if err != nil {
			return err
		}
	}
	t.selectModel(ctx, opts.Model, info, true)
	if opts.Prompt == "" {
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		t.sessionCtx = ctx
		t.refreshModels(installed)
		return chatui.Run(ctx, t.state(), t.messages, t.execute)
	}
	ctx, stop := signal.NotifyContext(ctx, os.Interrupt)
	defer stop()
	var prompt agent.ApprovalPrompter
	if terminal {
		prompt = chatui.TerminalApproval{}
	}
	if t.verbose && t.enabled() {
		fmt.Fprintln(os.Stderr, t.privacy())
	} else if t.enabled() && !t.cloud && t.approvals.Mode() == agent.ApprovalModeAuto && modelref.HasExplicitCloudSource(t.reviewer()) {
		fmt.Fprintln(os.Stderr, cloudReviewNotice)
	}
	var display displayResponseState
	var metrics api.Metrics
	sink := agent.EventSinkFunc(func(e agent.Event) error {
		switch e.Type {
		case agent.EventMessageDelta:
			if opts.WordWrap && opts.Format == "" {
				displayResponse(terminalText(e.Content), true, &display)
			} else {
				text := e.Content
				if terminal {
					text = terminalText(text)
				}
				_, err := fmt.Fprint(os.Stdout, text)
				return err
			}
		case agent.EventThinkingDelta:
			if !opts.HideThinking {
				fmt.Fprint(os.Stderr, terminalText(e.Thinking))
			}
		case agent.EventMetrics:
			if e.Metrics != nil {
				metrics = *e.Metrics
			}
		case agent.EventToolOutput:
			if t.verbose {
				fmt.Fprint(os.Stderr, terminalText(e.Content))
			}
		case agent.EventToolFinished:
			if e.ToolStatus == agent.ToolStatusDenied || t.verbose {
				fmt.Fprintln(os.Stderr, terminalText(e.ToolName+" · "+string(e.ToolStatus)+" · "+e.Content))
			}
		}
		return nil
	})
	err = t.run(ctx, chatui.Input{Text: opts.Prompt}, sink, prompt, "")
	if err == nil {
		fmt.Println()
	}
	if t.verbose {
		metrics.Summary()
	}
	return err
}

func (t *taskSession) enabled() bool {
	return !t.toolsOff && !t.off && t.opts.Format == "" && agent.SupportsTasks(t.info.Capabilities)
}

func (t *taskSession) selectModel(ctx context.Context, name string, info *api.ShowResponse, load bool) {
	t.approvals.ClearScopes()
	t.info = info
	t.opts.Model = agent.ModelID(name)
	t.cloud = info.RemoteHost != "" || info.RemoteModel != "" || modelref.HasExplicitCloudSource(t.opts.Model)
	applyShowResponseToRunOptions(&t.opts, info)
	if load {
		t.messages = slices.Clone(info.Messages)
		t.opts.Messages = nil
		t.opts.System = info.System
	} else {
		t.opts.LoadedMessages = nil
	}
	t.window = info.ServingContextLength
	if t.window == 0 {
		t.window = info.Details.ContextLength
	}
	if t.window == 0 {
		for key, n := range info.ModelInfo {
			if strings.HasSuffix(key, ".context_length") {
				if f, ok := n.(float64); ok {
					t.window = int(f)
					break
				}
			}
		}
	}
	t.allocated = 0
	if !t.off && !t.cloud {
		t.checkAllocation(ctx)
	}
	if t.window == 0 && !t.cloud {
		t.window = 8192
	}
	if t.enabled() && !t.homePending {
		t.loadSkills()
	}
}

func (t *taskSession) loadSkills() {
	if t.skills != nil {
		return
	}
	t.skills, _ = agent.LoadDefaultSkills(t.dir)
	if t.skills != nil {
		var reserved []string
		for _, cmd := range taskCommands {
			reserved = append(reserved, strings.TrimPrefix(cmd, "/"))
		}
		t.skills.ExcludeNames(reserved)
	}
}

func (t *taskSession) checkAllocation(ctx context.Context) {
	t.allocated = 0
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	if ps, err := t.client.ListRunning(ctx); err == nil {
		t.allocated = agent.Allocation(t.opts.Model, ps.Models, time.Now())
		if t.allocated > 0 {
			t.window = t.allocated
		}
	}
}

func (t *taskSession) reviewer() string {
	if t.override != "" && modelref.HasExplicitCloudSource(t.override) && !t.cloudEnabled {
		return ""
	}
	if t.override != "" {
		return t.override
	}
	if t.cloud && !t.cloudEnabled {
		return ""
	}
	return agent.DefaultReviewer(t.opts.Model, t.cloud, t.allocated)
}

func (t *taskSession) resolveReviewer(ctx context.Context, name string) (string, error) {
	id, err := agent.ReviewerOverride(name)
	if err != nil || id == "" {
		return "", err
	}
	if modelref.HasExplicitCloudSource(id) && !t.cloudEnabled {
		return "", errors.New("cloud is disabled")
	}
	info, err := t.client.Show(ctx, &api.ShowRequest{Model: id})
	var status api.StatusError
	if t.cloudEnabled && errors.As(err, &status) && status.StatusCode == 404 && slices.Contains([]string{"deepseek-v4.1-flash", "kimi-k3.1-pro", "glm-5.3"}, id) {
		id += ":cloud"
		info, err = t.client.Show(ctx, &api.ShowRequest{Model: id})
	}
	if err != nil {
		return "", err
	}
	if !slices.Contains(info.Capabilities, model.CapabilityCompletion) {
		return "", fmt.Errorf("%s is not a chat model", id)
	}
	id = agent.InteractiveModelID(id, info.RemoteHost != "" || info.RemoteModel != "")
	if modelref.HasExplicitCloudSource(id) && !t.cloudEnabled {
		return "", errors.New("cloud is disabled")
	}
	return id, nil
}

func (t *taskSession) setMode(mode string) {
	t.off = mode == "off"
	switch mode {
	case "auto":
		t.approvals.SetMode(agent.ApprovalModeAuto)
	case "full":
		t.approvals.SetMode(agent.ApprovalModeFull)
	default:
		t.approvals.SetMode(agent.ApprovalModeReview)
	}
}

func (t *taskSession) state() chatui.State {
	s := chatui.State{Model: agent.InteractiveModelID(t.opts.Model, t.cloud), Dir: t.dir, History: t.history, Verbose: t.verbose, MultiModal: t.opts.MultiModal, HideThinking: t.opts.HideThinking, SuppressThinking: t.suppressThinking, Context: t.window, WordWrap: t.opts.WordWrap, Commands: slices.Clone(taskCommands)}
	if t.enabled() {
		s.Permissions = &t.approvals
		s.Reviewer = t.reviewer()
		if t.skills != nil {
			s.SkillDescriptions = map[string]string{}
			for _, sk := range t.skills.List() {
				s.SkillDescriptions["/"+sk.Name] = sk.Description
				s.Commands = append(s.Commands, "/"+sk.Name)
			}
		}
	}
	return s
}

const cloudReviewNotice = "Cloud review sends your request and proposed actions, including tool arguments, to Ollama Cloud."

func (t *taskSession) privacy() string {
	var lines []string
	if t.cloud {
		lines = append(lines, "Cloud chat sends the conversation, attachments and tool results to Ollama Cloud.")
		if t.enabled() {
			lines = append(lines, "The system prompt can include project instructions and skill descriptions.")
		}
	}
	if t.enabled() && t.approvals.Mode() == agent.ApprovalModeAuto && modelref.HasExplicitCloudSource(t.reviewer()) {
		lines = append(lines, cloudReviewNotice)
	}
	if t.enabled() && t.web && t.cloudEnabled {
		lines = append(lines, "Web tools send queries and URLs to Ollama Cloud when used.")
	}
	if len(lines) == 0 {
		return "Cloud chat, cloud review and web tools are off."
	}
	return strings.Join(lines, "\n")
}

func (t *taskSession) core() (*agent.Session, agent.RunOptions) {
	s := &agent.Session{Client: t.client, WorkingDir: t.dir, DisableTools: !t.enabled(), SupportsImages: t.opts.MultiModal, ApprovalState: &t.approvals}
	opts := agent.RunOptions{Model: t.opts.Model, Messages: t.messages, SystemPrompt: t.opts.System, Options: t.opts.Options, Think: t.opts.Think, Format: t.opts.Format, IgnoreModelMessages: true}
	if t.off && !t.cloud {
		// The server can prepend saved messages itself on an ordinary one-shot run.
		opts.Messages = nil
		opts.IgnoreModelMessages = false
		opts.SystemPrompt = ""
	}
	if !t.off && t.opts.Format == "" {
		s.Compactor = &agent.SimpleCompactor{Client: s.Client, Options: agent.CompactionOptions{ContextWindowTokens: t.window}}
	}
	if t.enabled() {
		s.Tools = &agent.Registry{}
		for _, tool := range []agent.Tool{&tools.Read{}, &tools.Edit{}, &tools.Write{}, &tools.Bash{}} {
			s.Tools.Register(tool)
		}
		if t.web && t.cloudEnabled {
			s.Tools.Register(&tools.WebSearch{Client: t.client})
			s.Tools.Register(&tools.WebFetch{Client: t.client})
		}
		s.Skills = t.skills
		if t.skills != nil && len(t.skills.List()) > 0 {
			s.Tools.Register(&tools.Skill{Catalog: t.skills})
		}
		if !t.systemOff {
			opts.SystemPrompt = agent.TaskPrompt(t.opts.System, t.dir, s.Tools, s.Skills, t.window)
		}
	}
	return s, opts
}

type taskApproval struct {
	session *taskSession
	state   *agent.ApprovalState
	next    agent.ApprovalPrompter
}

func (a taskApproval) PromptApproval(ctx context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	t := a.session
	if t.approvals.Mode() == agent.ApprovalModeAuto && t.override == "" && !t.cloud {
		t.checkAllocation(ctx)
	}
	reviewer := t.reviewer()
	if t.approvals.Mode() == agent.ApprovalModeAuto && reviewer == "" && a.next == nil {
		return agent.Approval{Reason: "No eligible reviewer. Choose a model with --review-model or run interactively."}, nil
	}
	p := agent.AutoReviewPrompter{State: a.state, Reviewer: &agent.AutoReviewer{Client: t.client, Model: reviewer}, Next: a.next, DenyOnFailure: a.next != nil, EscalateDeny: a.next != nil}
	return p.PromptApproval(ctx, req)
}

func (t *taskSession) run(ctx context.Context, in chatui.Input, sink agent.EventSink, human agent.ApprovalPrompter, skill string) error {
	if t.enabled() && t.homePending {
		if human == nil {
			return errors.New("confirm home folder access in a terminal")
		}
		req := agent.ApprovalRequest{WorkingDir: t.dir}
		req.AddToolCall("", "Work in your home folder? The model could read your files.", "", map[string]any{"path": t.dir})
		a, err := human.PromptApproval(ctx, req)
		if err != nil {
			return err
		}
		if !a.Allow {
			return errors.New("home folder access declined")
		}
		t.homePending = false
		t.loadSkills()
	}
	if t.opts.MultiModal {
		text, imgs, err := filedata.Extract(in.Text)
		if err != nil {
			return err
		}
		in.Text = text
		in.Images = append(in.Images, imgs...)
	}
	s, options := t.core()
	options.SkillName = skill
	user := api.Message{Role: "user", Content: in.Text, Images: in.Images}
	options.NewMessages = []api.Message{user}
	var answer strings.Builder
	s.EventSinks = []agent.EventSink{sink, agent.EventSinkFunc(func(e agent.Event) error {
		if e.Type == agent.EventMessageDelta {
			answer.WriteString(e.Content)
		}
		return nil
	})}
	s.ApprovalPrompter = taskApproval{t, s.ApprovalState, human}
	result, err := s.Run(ctx, options)
	if !t.off && !t.cloud && t.allocated == 0 && ctx.Err() == nil {
		t.checkAllocation(ctx)
	}
	if result != nil {
		t.messages = result.Messages
		t.opts.Messages = append(t.opts.Messages, user)
		if answer.Len() > 0 {
			t.opts.Messages = append(t.opts.Messages, api.Message{Role: "assistant", Content: answer.String()})
		}
		if result.Status == agent.RunStatusDenied {
			return errors.New("tool execution denied")
		}
		if result.Status == agent.RunStatusCanceled {
			return context.Canceled
		}
	}
	return err
}
