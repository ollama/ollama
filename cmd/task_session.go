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
	sessionCtx   context.Context //nolint:containedctx // Picker refreshes live until the session exits, across multiple commands.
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
	conversation                                       taskConversation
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
		ok, err := tui.RunConfirm(fmt.Sprintf("You're in your home folder, so %s could read any of your files.\nWork here anyway?", tui.TerminalText(opts.Model)))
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
		state := chatui.State{SessionState: t.state(), Preferences: chatui.Preferences{
			History: t.history, Verbose: t.verbose, WordWrap: t.opts.WordWrap, HideThinking: t.opts.HideThinking,
		}}
		state.InitialSuggestion = t.suggestion("", "")
		return chatui.Run(ctx, state, t.conversation.prompt, t.execute)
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
		switch data := e.Payload.(type) {
		case *agent.MessageDelta:
			if opts.WordWrap && opts.Format == "" {
				displayResponse(tui.TerminalText(data.Content), true, &display)
			} else {
				text := data.Content
				if terminal {
					text = tui.TerminalText(text)
				}
				_, err := fmt.Fprint(os.Stdout, text)
				return err
			}
		case *agent.ThinkingDelta:
			if !opts.HideThinking {
				fmt.Fprint(os.Stderr, tui.TerminalText(data.Thinking))
			}
		case *agent.MetricsEvent:
			if data.Metrics != nil {
				metrics = *data.Metrics
			}
		case *agent.ToolOutput:
			if t.verbose {
				fmt.Fprint(os.Stderr, tui.TerminalText(data.Content))
			}
		case *agent.ToolFinished:
			if data.ToolStatus == agent.ToolStatusDenied || t.verbose {
				fmt.Fprintln(os.Stderr, tui.TerminalText(data.ToolName+" · "+string(data.ToolStatus)+" · "+data.Content))
			}
		}
		return nil
	})
	_, err = t.run(ctx, chatui.Input{Text: opts.Prompt}, sink, prompt, "")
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
		t.conversation.load(info.Messages)
		t.opts.System = info.System
	}
	// The legacy run options also track history. Keep it out of agent turns.
	t.opts.Messages, t.opts.LoadedMessages = nil, nil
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
		for _, cmd := range t.commands() {
			for _, name := range append([]string{cmd.Name}, cmd.Aliases...) {
				reserved = append(reserved, strings.TrimPrefix(name, "/"))
			}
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

func approvalMode(mode string) (agent.ApprovalMode, bool) {
	switch mode {
	case "ask":
		return agent.ApprovalModeReview, true
	case "auto":
		return agent.ApprovalModeAuto, true
	case "full":
		return agent.ApprovalModeFull, true
	default:
		return agent.ApprovalModeReview, false
	}
}

func (t *taskSession) setMode(mode string) {
	t.off = mode == "off"
	value, _ := approvalMode(mode)
	t.approvals.SetMode(value)
}

func (t *taskSession) state() chatui.SessionState {
	s := chatui.SessionState{
		Model: agent.InteractiveModelID(t.opts.Model, t.cloud), Dir: t.dir, Context: t.window,
		MultiModal:       t.opts.MultiModal,
		SuppressThinking: t.suppressThinking,
		Commands:         t.commands(),
	}
	if t.opts.Think != nil {
		s.ThinkingEffort = fmt.Sprint(t.opts.Think.Value)
	}
	if t.enabled() {
		s.Permissions = &t.approvals
		s.Reviewer = t.reviewer()
		if t.skills != nil {
			for _, sk := range t.skills.List() {
				s.Commands = append(s.Commands, chatui.Command{Name: "/" + sk.Name, Description: sk.Description, Resolve: func(name, arg string) chatui.Invocation {
					skill := strings.TrimPrefix(name, "/")
					return chatui.Skill{Name: skill, Prompt: skillPrompt(skill, arg)}
				}})
			}
		}
	}
	return s
}

const cloudReviewNotice = "Cloud review sends your request and proposed actions, including tool arguments, to Ollama Cloud."

func (t *taskSession) privacy() string {
	return taskPrivacy(t.cloud, t.enabled(), t.approvals.Mode() == agent.ApprovalModeAuto && modelref.HasExplicitCloudSource(t.reviewer()), t.web && t.cloudEnabled)
}

func taskPrivacy(cloud, tools, review, web bool) string {
	var lines []string
	if cloud {
		lines = append(lines, "Cloud chat sends the conversation, attachments and tool results to Ollama Cloud.")
		if tools {
			lines = append(lines, "The system prompt can include project instructions and skill descriptions.")
		}
	}
	if tools && review {
		lines = append(lines, cloudReviewNotice)
	}
	if tools && web {
		lines = append(lines, "Web tools send queries and URLs to Ollama Cloud when used.")
	}
	if len(lines) == 0 {
		return "Cloud chat, cloud review and web tools are off."
	}
	return strings.Join(lines, "\n")
}

func (t *taskSession) core() (*agent.Session, agent.RunOptions) {
	s := &agent.Session{
		Client: t.client, WorkingDir: t.dir, DisableTools: !t.enabled(),
		SupportsImages: t.opts.MultiModal, ApprovalState: &t.approvals,
	}
	opts := agent.RunOptions{
		Model: t.opts.Model, Messages: t.conversation.prompt, SystemPrompt: t.opts.System,
		Options: t.opts.Options, Think: t.opts.Think, Format: t.opts.Format, IgnoreModelMessages: true,
	}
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
	next    agent.ApprovalPrompter
}

func (a taskApproval) PromptApproval(ctx context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	t := a.session
	if t.approvals.Mode() == agent.ApprovalModeAuto && t.override == "" && !t.cloud {
		t.checkAllocation(ctx)
	}
	p := agent.AutoReviewPrompter{
		State:    &t.approvals,
		Reviewer: &agent.AutoReviewer{Client: t.client, Model: t.reviewer()},
		Next:     a.next,
	}
	return p.PromptApproval(ctx, req)
}

func (t *taskSession) run(ctx context.Context, in chatui.Input, sink agent.EventSink, human agent.ApprovalPrompter, skill string) (chatui.Suggest, error) {
	if t.enabled() && t.homePending {
		if human == nil {
			return nil, errors.New("confirm home folder access in a terminal")
		}
		req := agent.ApprovalRequest{WorkingDir: t.dir}
		req.AddToolCall("", "Work in your home folder? The model could read your files.", "", map[string]any{"path": t.dir})
		a, err := human.PromptApproval(ctx, req)
		if err != nil {
			return nil, err
		}
		if a.Decision != agent.ApproveOnce && a.Decision != agent.ApproveAll {
			return nil, errors.New("home folder access declined")
		}
		t.homePending = false
		t.loadSkills()
	}
	if t.opts.MultiModal {
		text, imgs, err := filedata.Extract(in.Text)
		if err != nil {
			return nil, err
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
		if data, ok := e.Payload.(*agent.MessageDelta); ok {
			answer.WriteString(data.Content)
		}
		return nil
	})}
	s.ApprovalPrompter = taskApproval{session: t, next: human}
	result, err := s.Run(ctx, options)
	if !t.off && !t.cloud && t.allocated == 0 && ctx.Err() == nil {
		t.checkAllocation(ctx)
	}
	if result != nil {
		t.conversation.applyTurn(result, user, answer.String())
		if result.Status == agent.RunStatusDenied {
			return nil, errors.New("tool execution denied")
		}
		if result.Status == agent.RunStatusCanceled {
			return nil, context.Canceled
		}
	}
	if err != nil || ctx.Err() != nil {
		return nil, err
	}
	return t.followupSuggestion(result, user, skill), nil
}
