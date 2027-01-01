package cmd

import (
	"context"
	"errors"
	"fmt"
	"maps"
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

const experimentalChatFlag = "experimental-chat"

var taskFlags = []string{"auto", "yolo", "review-model", "permission-mode", "x-auto-verify"}

func addTaskFlags(cmd *cobra.Command) {
	flags := cmd.Flags()
	flags.BoolP(experimentalChatFlag, "x", false, "Use experimental chat (see ollama run -x --help)")
	flags.String("review-model", "", "Choose an Ollama model for Auto review (MODEL or MODEL:cloud)")
	flags.String("permission-mode", "", "Select the agent's approval mode: ask (allow ordinary edits in the working directory, ask before shell commands), auto, or full (allow every action)")
	flags.Bool("auto", false, "Enable tools with auto review (default in interactive chat)")
	flags.Bool("x-auto-verify", false, "Experimentally verify work after five or more tool calls")
	flags.Bool("yolo", false, "Enable tools and run them without approval")
	cmd.MarkFlagsMutuallyExclusive("auto", "yolo", "permission-mode")
	for _, name := range taskFlags {
		flags.MarkHidden(name)
	}

	use, help := cmd.Use, cmd.HelpFunc()
	cmd.SetHelpFunc(func(cmd *cobra.Command, args []string) {
		enabled := experimentalChat(cmd)
		cmd.Use = use
		if enabled {
			cmd.Use = "run -x [MODEL] [PROMPT]"
		}
		for _, name := range taskFlags {
			flags.Lookup(name).Hidden = !enabled
		}
		help(cmd, args)
	})
}

func experimentalChat(cmd *cobra.Command) bool {
	enabled, _ := cmd.Flags().GetBool(experimentalChatFlag)
	return enabled
}

func validateRunArgs(cmd *cobra.Command, args []string) error {
	if experimentalChat(cmd) {
		return nil
	}
	for _, name := range taskFlags {
		if cmd.Flags().Changed(name) {
			return fmt.Errorf("--%s requires -x", name)
		}
	}
	return cobra.MinimumNArgs(1)(cmd, args)
}

func runPermissionMode(cmd *cobra.Command, interactive bool) string {
	if !experimentalChat(cmd) {
		return "off"
	}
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

func homePlace(dir string) string {
	if inHome(dir) {
		return "your home directory"
	}
	return "a directory containing your home directory"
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

func useAgentSession(interactive bool, opts runOptions, info *api.ShowResponse) bool {
	if !slices.Contains(info.Capabilities, model.CapabilityCompletion) || (!interactive && opts.Prompt == "") {
		return false
	}
	if opts.Prompt == "" && slices.Contains(info.Capabilities, model.CapabilityAudio) && !agent.SupportsTasks(info.Capabilities) {
		return false
	}
	if opts.Think.IsString() {
		if info.Thinking.Valid() {
			if !info.Thinking.Supports(opts.Think.Value) {
				return false
			}
		} else if !slices.Contains(info.Capabilities, model.CapabilityThinking) {
			return false
		}
	}
	return (opts.Format == "" || opts.Format == "json") && opts.KeepAlive == nil && opts.Runner == "" &&
		!(opts.MultiModal && hasAudio(opts.Prompt))
}

func taskCloudEnabled(ctx context.Context, client *api.Client) bool {
	if envconfig.NoCloud() {
		return false
	}
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	status, err := client.CloudStatusExperimental(ctx)
	return err == nil && !status.Cloud.Disabled
}

func taskSignedIn(ctx context.Context, client *api.Client) bool {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	user, err := client.Whoami(ctx)
	return err == nil && user != nil && (user.Name != "" || user.Email != "")
}

type taskSession struct {
	sessionCtx   context.Context //nolint:containedctx // Picker refreshes live until the session exits, across multiple commands.
	inventory    modelInventory
	modelRefresh *modelRefresh

	client                                             *api.Client
	opts                                               runOptions
	info                                               *api.ShowResponse
	dir, override                                      string
	cloud, cloudEnabled, web, overrideRemote           bool
	webSetting                                         string
	toolsOff, systemOff, verbose, history, homePending bool
	systemSet, autoVerify                              bool
	allocated, window                                  int
	skills                                             *agent.SkillCatalog
	trusted                                            bool
	conversation                                       taskConversation
	outputs                                            tools.ShellOutputs
	approvals                                          agent.ApprovalState
}

// toolSpacing tracks just enough of the streamed reply to leave a blank
// line before a tool call, even when the newlines arrive in separate chunks.
type toolSpacing struct {
	hasText  bool
	newlines int
}

func (s *toolSpacing) add(chunk string) {
	s.hasText = s.hasText || strings.TrimSpace(chunk) != ""
	end := len(strings.TrimRight(chunk, "\n"))
	if end > 0 {
		s.newlines = 0
	}
	s.newlines += len(chunk) - end
}

func runAgentSession(cmd *cobra.Command, client *api.Client, opts runOptions, info *api.ShowResponse, mode string, installed *api.ListResponse) error {
	ctx := cmd.Context()
	dir, err := os.Getwd()
	if err != nil {
		return err
	}
	terminal := isInteractiveTerminal() && term.IsTerminal(int(os.Stderr.Fd()))
	holdsHome, _ := tools.ContainsHome(dir)
	t := &taskSession{client: client, dir: dir, opts: opts, history: !envconfig.NoHistory(), homePending: holdsHome && mode != "full"}
	defer t.outputs.Close()
	t.setMode(mode)
	t.verbose, _ = cmd.Flags().GetBool("verbose")
	t.autoVerify, _ = cmd.Flags().GetBool("x-auto-verify")
	if t.homePending && agent.SupportsTasks(info.Capabilities) && opts.Format == "" {
		if !terminal {
			return fmt.Errorf("you're in %s. Run from a folder that doesn't contain your home directory to use tools", homePlace(dir))
		}
		if _, err := t.trustFolder(ctx, chatui.TerminalTrustPrompter{}); err != nil {
			if errors.Is(err, context.Canceled) || errors.Is(err, errUntrusted) {
				return nil
			}
			return err
		}
	}
	raw, _ := cmd.Flags().GetString("review-model")
	remote := info.RemoteHost != "" || info.RemoteModel != "" || modelref.HasExplicitCloudSource(opts.Model)
	discover := opts.Prompt == "" && !remote
	if !discover || raw != "" {
		t.cloudEnabled = taskCloudEnabled(ctx, client)
		if t.cloudEnabled && !discover {
			t.web = taskSignedIn(ctx, client)
		}
	}
	if raw != "" {
		if err := t.setReviewer(ctx, raw); err != nil {
			return err
		}
	}
	if opts.Prompt == "" {
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		t.sessionCtx = ctx
		t.selectModel(ctx, opts.Model, info, true)
		var prompt chatui.TrustPrompter
		if terminal {
			prompt = chatui.TerminalTrustPrompter{}
		}
		if err := t.loadSkills(ctx, prompt); err != nil {
			if errors.Is(err, context.Canceled) || errors.Is(err, errUntrusted) {
				return nil
			}
			return err
		}
		state := chatui.State{SessionState: t.state(), Preferences: chatui.Preferences{
			History: t.history, Verbose: t.verbose, WordWrap: t.opts.WordWrap,
			HideThinking: opts.HideThinking,
		}}
		if discover {
			state.DiscoverAccount = t.discoverAccount()
			t.inventory.list = installed
		} else {
			t.refreshModels(installed)
		}
		state.InitialAllocation = t.loadModel()
		return chatui.Run(ctx, state, t.conversation.prompt, t.execute)
	}
	t.selectModel(ctx, opts.Model, info, true)
	ctx, stop := signal.NotifyContext(ctx, os.Interrupt)
	defer stop()
	if t.verbose && t.enabled() {
		fmt.Fprintln(os.Stderr, t.privacy())
	} else if t.enabled() && !t.cloud && t.approvals.Mode() == agent.ApprovalModeAuto && t.cloudReviewer() {
		fmt.Fprintln(os.Stderr, cloudReviewNotice)
	}
	var display displayResponseState
	separate := false
	var spacing toolSpacing
	startOutput := func() {
		if separate {
			fmt.Print("\n\n")
			display = displayResponseState{}
			separate = false
		}
	}
	plainText := !term.IsTerminal(int(os.Stdout.Fd()))
	var metrics api.Metrics
	reviews := make(map[string]*agent.ReviewDecision)
	sink := agent.EventSinkFunc(func(e agent.Event) error {
		switch data := e.Payload.(type) {
		case *agent.VerificationStarted:
			display.endThinking(plainText)
			spacing = toolSpacing{}
			separate = !terminal
			if terminal {
				fmt.Println()
				display = displayResponseState{}
			}
			if terminal || t.verbose {
				fmt.Fprintln(os.Stderr, "Verifying…")
			}
		case *agent.VerificationComplete:
			display.endThinking(plainText)
			if terminal || t.verbose {
				fmt.Fprintln(os.Stderr, "✓ Verification complete")
			}
		case *agent.MessageDelta:
			display.endThinking(plainText)
			startOutput()
			spacing.add(data.Content)
			if opts.WordWrap && opts.Format == "" {
				displayResponse(tui.TerminalText(data.Content), true, &display)
			} else {
				content := data.Content
				if terminal {
					content = tui.TerminalText(content)
				}
				_, err := fmt.Fprint(os.Stdout, content)
				return err
			}
		case *agent.ThinkingDelta:
			if !opts.HideThinking {
				startOutput()
				display.showThinking(tui.TerminalText(data.Thinking), opts.WordWrap, plainText)
			}
		case *agent.ToolCallDetected:
			display.endThinking(plainText)
			if spacing.hasText {
				fmt.Print(strings.Repeat("\n", max(0, 2-spacing.newlines)))
				display = displayResponseState{}
			}
			spacing = toolSpacing{}
		case *agent.MetricsEvent:
			if data.Metrics != nil {
				metrics = *data.Metrics
			}
		case *agent.ApprovalReviewed:
			for _, id := range data.ToolCallIDs {
				reviews[id] = data.Review
			}
		case *agent.ToolOutput:
			if t.verbose {
				fmt.Fprint(os.Stderr, tui.TerminalText(data.Content))
			}
		case *agent.ToolFinished:
			if data.ToolStatus == agent.ToolStatusDenied {
				reason := "use --yolo to allow"
				if review := reviews[data.ToolCallID]; review != nil {
					reason = strings.Join(strings.Fields(review.Rationale), " ")
				} else if t.approvals.Mode() == agent.ApprovalModeAuto {
					reason = "no reviewer; use --review-model or --yolo"
				}
				fmt.Fprintln(os.Stderr, tui.TerminalText(fmt.Sprintf("Skipped: %s (%s)", callSummary(data.ToolName, data.Args), reason)))
			} else if t.verbose {
				fmt.Fprintln(os.Stderr, tui.TerminalText(data.ToolName+" ("+string(data.ToolStatus)+") "+data.Content))
			} else if verb := map[string]string{"edit": "Edited", "write": "Wrote"}[data.ToolName]; verb != "" && data.ToolStatus == agent.ToolStatusDone {
				path, _ := data.Args["path"].(string)
				fmt.Fprintln(os.Stderr, tui.TerminalText(verb+": "+strings.Join(strings.Fields(path), " ")))
			}
		}
		return nil
	})
	err = t.run(ctx, chatui.Input{Text: opts.Prompt}, sink, skipApproval{}, "")
	display.endThinking(plainText)
	if err == nil {
		fmt.Println()
	}
	if t.verbose {
		metrics.Summary()
	}
	return err
}

func (t *taskSession) discoverAccount() chatui.SessionRefresh {
	client, allowed := t.client, t.cloudEnabled
	return func(ctx context.Context) func() chatui.SessionState {
		enabled := allowed || taskCloudEnabled(ctx, client)
		signedIn := enabled && taskSignedIn(ctx, client)
		return func() chatui.SessionState {
			// /web on has already checked both services more recently.
			if t.webSetting != "on" {
				if t.cloudEnabled != enabled {
					t.replaceInventory(modelInventory{list: t.inventory.list})
				}
				t.cloudEnabled, t.web = enabled, signedIn && t.webSetting != "off"
			}
			if t.modelRefresh == nil && t.inventory.expires.IsZero() {
				t.refreshModels(t.inventory.list)
			}
			return t.state()
		}
	}
}

func (t *taskSession) enabled() bool {
	return !t.toolsOff && t.opts.Format == "" && agent.SupportsTasks(t.info.Capabilities)
}

func (t *taskSession) selectModel(ctx context.Context, name string, info *api.ShowResponse, load bool) {
	starting := t.sessionCtx != nil && t.info == nil
	t.approvals.ClearScopes()
	t.info = info
	t.cloud = info.RemoteHost != "" || info.RemoteModel != "" || modelref.HasExplicitCloudSource(name)
	t.opts.Model = name
	applyShowResponseToRunOptions(&t.opts, info)
	if load {
		t.outputs.Clear()
		// The server also prepends Modelfile MESSAGE entries on each request.
		t.conversation.load(info.Messages)
		t.systemSet = false
	}
	if !t.systemSet {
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
	if !starting && !t.cloud {
		t.checkAllocation(ctx)
	}
	if t.window == 0 && !t.cloud {
		t.window = 8192
	}
}

func (t *taskSession) loadSkills(ctx context.Context, human chatui.TrustPrompter) error {
	if t.skills != nil || !t.enabled() {
		return nil
	}
	project := ""
	hasSkills := !inHome(t.dir) && agent.HasProjectSkills(t.dir)
	if t.homePending || hasSkills {
		trusted, err := t.trustFolder(ctx, human)
		if err != nil {
			return err
		}
		if trusted && hasSkills {
			project = t.dir
		}
	}
	t.skills, _ = agent.LoadDefaultSkills(project)
	if t.skills != nil {
		var reserved []string
		for _, cmd := range t.commands() {
			for _, name := range append([]string{cmd.Name}, cmd.Aliases...) {
				reserved = append(reserved, strings.TrimPrefix(name, "/"))
			}
		}
		t.skills.ExcludeNames(reserved)
	}
	return nil
}

var errUntrusted = errors.New("folder is not trusted")

func (t *taskSession) trustFolder(ctx context.Context, human chatui.TrustPrompter) (bool, error) {
	if !t.trusted && t.approvals.Mode() != agent.ApprovalModeFull {
		if human == nil {
			if t.homePending {
				return false, errors.New("confirm home folder access in a terminal")
			}
			return false, nil
		}
		trusted, err := human.TrustFolder(ctx, t.dir)
		if err != nil {
			return false, err
		}
		if !trusted {
			return false, errUntrusted
		}
	}
	t.trusted, t.homePending = true, false
	return true, nil
}

// loadModel loads the model while the person types. A message that comes first waits for it,
// so the load doesn't stop then.
func (t *taskSession) loadModel() chatui.SessionRefresh {
	refresh := t.allocationRefresh()
	if refresh == nil {
		return nil
	}
	session, client := t.sessionCtx, t.client
	load := &api.GenerateRequest{Model: t.opts.Model, Options: maps.Clone(t.opts.Options)}
	return func(ctx context.Context) func() chatui.SessionState {
		_ = client.Generate(session, load, func(api.GenerateResponse) error { return nil }) // The first message shows what's wrong.
		return refresh(ctx)
	}
}

func (t *taskSession) allocationRefresh() chatui.SessionRefresh {
	if t.cloud {
		return nil
	}
	client, model, info := t.client, t.opts.Model, t.info
	return func(ctx context.Context) func() chatui.SessionState {
		allocated := activeAllocation(ctx, client, model)
		return func() chatui.SessionState {
			if t.info == info { // A command can have switched to another model.
				t.setAllocation(allocated)
			}
			return t.state()
		}
	}
}

func (t *taskSession) checkAllocation(ctx context.Context) {
	t.setAllocation(activeAllocation(ctx, t.client, t.opts.Model))
}

func (t *taskSession) setAllocation(allocated int) {
	t.allocated = allocated
	if allocated > 0 {
		t.window = allocated
	}
}

func activeAllocation(ctx context.Context, client *api.Client, model string) int {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	ps, err := client.ListRunning(ctx)
	if err != nil {
		return 0
	}
	return agent.Allocation(model, ps.Models, time.Now())
}

func (t *taskSession) reviewer() string {
	if t.override != "" && (t.overrideRemote || modelref.HasExplicitCloudSource(t.override)) && !t.cloudEnabled {
		return ""
	}
	if t.override != "" {
		return t.override
	}
	if t.cloud && !t.cloudEnabled {
		return ""
	}
	return agent.DefaultReviewer(t.opts.Model, t.cloud, t.allocated, t.info)
}

func (t *taskSession) cloudReviewer() bool {
	id := t.reviewer()
	return id != "" && (t.overrideRemote || modelref.HasExplicitCloudSource(id))
}

func (t *taskSession) setReviewer(ctx context.Context, name string) error {
	if id, err := agent.ReviewerOverride(name); err != nil || id == "" {
		return err
	}
	info, id, err := showRunModel(ctx, t.client, strings.TrimSpace(name), "", t.cloudEnabled)
	var status api.StatusError
	if t.cloudEnabled && errors.As(err, &status) && status.StatusCode == 404 && slices.Contains([]string{"deepseek-v4.1-flash", "kimi-k3.1-pro", "glm-5.3"}, id) {
		id += ":cloud"
		info, err = t.client.Show(ctx, &api.ShowRequest{Model: id})
	}
	if err != nil {
		return err
	}
	if !slices.Contains(info.Capabilities, model.CapabilityCompletion) {
		return fmt.Errorf("%s is not a chat model", id)
	}
	remote := info.RemoteHost != "" || info.RemoteModel != "" || modelref.HasExplicitCloudSource(id)
	if remote && !t.cloudEnabled {
		return errors.New("cloud is disabled")
	}
	t.override, t.overrideRemote = id, remote
	return nil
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
	value, _ := approvalMode(mode)
	t.approvals.SetMode(value)
}

func (t *taskSession) state() chatui.SessionState {
	s := chatui.SessionState{
		Model: t.modelLabel(), Dir: t.dir, Context: t.window,
		MultiModal:       t.opts.MultiModal,
		SuppressThinking: t.opts.HideThinking,
		Loaded:           t.cloud || t.allocated > 0,
		Commands:         t.commands(),
	}
	if t.opts.Think != nil {
		s.ThinkingEffort = fmt.Sprint(t.opts.Think.Value)
	}
	if controls := t.opts.ThinkingControls; controls != nil {
		s.DefaultEffort, _ = controls.Default.(string)
	}
	if t.enabled() {
		s.Permissions = &t.approvals
		s.Reviewer = t.reviewer()
		s.ReviewerPending = !t.cloud && t.override == "" && t.allocated == 0 && agent.LargeEnoughToReview(t.info)
		if t.skills != nil {
			for _, sk := range t.skills.List() {
				s.Commands = append(s.Commands, chatui.Command{Name: "/" + sk.Name, Description: skillDescription(sk.Description), Resolve: func(name, arg string) chatui.Invocation {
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
	return taskPrivacy(t.cloud, t.enabled(), t.approvals.Mode() == agent.ApprovalModeAuto && t.cloudReviewer(), t.web && t.cloudEnabled)
}

func taskPrivacy(cloud, tools, review, web bool) string {
	var lines []string
	if cloud {
		lines = append(lines, "Cloud chat sends the conversation, attachments and tool results to Ollama Cloud.")
		if tools {
			lines = append(lines, "The system prompt can include instructions from AGENTS.md and skill descriptions.")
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

func (t *taskSession) compactor() *agent.SimpleCompactor {
	return &agent.SimpleCompactor{Client: t.client, Options: agent.CompactionOptions{ContextWindowTokens: t.window}}
}

func (t *taskSession) core() (*agent.Session, agent.RunOptions) {
	return t.coreFor(t.conversation.prompt)
}

func (t *taskSession) coreFor(prompt []api.Message) (*agent.Session, agent.RunOptions) {
	s := &agent.Session{
		Client: t.client, WorkingDir: t.dir, DisableTools: !t.enabled(),
		SupportsImages: t.opts.MultiModal, ApprovalState: &t.approvals,
	}
	opts := agent.RunOptions{
		Model: t.opts.Model, Messages: prompt, SystemPrompt: t.opts.System,
		Options: t.opts.Options, Think: t.opts.Think, Format: t.opts.Format,
	}
	if t.opts.Format == "" {
		s.Compactor = t.compactor()
	}
	if t.enabled() {
		opts.AutoVerify = t.autoVerify
		s.Tools = &agent.Registry{}
		for _, tool := range []agent.Tool{&tools.Read{Outputs: &t.outputs}, &tools.Edit{}, &tools.Write{}, &tools.Bash{Outputs: &t.outputs}} {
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
		if !t.systemOff && !t.homePending {
			opts.SystemPrompt = agent.TaskPrompt(t.opts.System, t.dir, s.Tools, s.Skills, t.window)
		}
	}
	// A leading empty system message prevents the server from restoring the Modelfile SYSTEM.
	if t.systemSet && opts.SystemPrompt == "" {
		opts.Messages = append([]api.Message{{Role: "system"}}, opts.Messages...)
	}
	return s, opts
}

type taskApproval struct {
	session *taskSession
	next    agent.ApprovalPrompter
}

func (a taskApproval) refreshReviewer(ctx context.Context) error {
	t := a.session
	if t.approvals.Mode() != agent.ApprovalModeAuto || t.override != "" || t.cloud {
		return nil
	}
	t.checkAllocation(ctx)
	if reporter, ok := a.next.(interface {
		ReportReviewer(ctx context.Context, reviewer string, window int) error
	}); ok {
		return reporter.ReportReviewer(ctx, t.reviewer(), t.window)
	}
	return nil
}

func (a taskApproval) EffectiveMode(ctx context.Context) agent.ApprovalMode {
	// Reporting only fails when the turn is canceled, which stops the batch.
	_ = a.refreshReviewer(ctx)
	return a.session.approvals.EffectiveMode(a.session.reviewer() != "")
}

func (a taskApproval) PromptApproval(ctx context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	t := a.session
	if err := a.refreshReviewer(ctx); err != nil {
		return agent.Approval{}, err
	}
	p := agent.AutoReviewPrompter{
		State:    &t.approvals,
		Reviewer: &agent.AutoReviewer{Client: t.client, Model: t.reviewer(), Remote: t.overrideRemote, OutputFiles: t.outputs.Referenced(req.Calls)},
		Next:     a.next,
	}
	return p.PromptApproval(ctx, req)
}

type skipApproval struct{}

func (skipApproval) TrustFolder(context.Context, string) (bool, error) { return true, nil }

func (skipApproval) PromptApproval(_ context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	reason := "The user is away and cannot approve this. It did not run, and neither will any other call that needs approval, including every shell command. Finish what you can with the remaining tools, then say what you could not do."
	if req.DeniedReview != nil {
		reason = "Auto review refused this action, so it did not run: " + req.DeniedReview.Rationale + "\nDo not retry it. Finish what you can without it, then say what you could not do."
	}
	return agent.Approval{Decision: agent.DenyCalls, Reason: reason, Review: req.DeniedReview}, nil
}

func callSummary(name string, args map[string]any) string {
	for _, key := range []string{"command", "path", "url", "query", "name"} {
		value, _ := args[key].(string)
		line, _, more := strings.Cut(strings.TrimSpace(value), "\n")
		if line == "" {
			continue
		}
		if more {
			line += " …"
		}
		if key == "command" {
			return line
		}
		return name + " " + line
	}
	return name
}

type requestReporter interface {
	ReportRequest(context.Context, api.ChatRequest) error
}

func (t *taskSession) run(ctx context.Context, in chatui.Input, sink agent.EventSink, human agent.ApprovalPrompter, skill string) error {
	truster, _ := human.(chatui.TrustPrompter)
	if err := t.loadSkills(ctx, truster); err != nil {
		return err
	}
	if t.opts.MultiModal {
		text, imgs, err := filedata.Extract(in.Text)
		if err != nil {
			return err
		}
		in.Text = text
		in.Images = append(in.Images, imgs...)
	}
	// Stage the shorter history until the first request passes preflight. In
	// particular, don't append over a sent message we may need to keep.
	next := t.conversation
	if in.Back > 0 {
		next.back(in.Back)
	}
	s, options := t.coreFor(next.prompt)
	// Only the conversation client participates. Review and compaction have private prompts.
	started := false
	s.ReportRequest = func(ctx context.Context, req api.ChatRequest) error {
		if reporter, ok := sink.(requestReporter); ok {
			if err := reporter.ReportRequest(ctx, req); err != nil {
				return err
			}
		}
		started = true
		return nil
	}
	options.SkillName = skill
	options.NewMessages = []api.Message{{Role: "user", Content: in.Text, Images: in.Images}}
	s.EventSinks = []agent.EventSink{sink}
	s.ApprovalPrompter = taskApproval{session: t, next: human}
	result, err := s.Run(ctx, options)
	if result != nil {
		if t.systemSet && options.SystemPrompt == "" && len(result.Messages) > 0 && result.Messages[0].Role == "system" && result.Messages[0].Content == "" {
			result.Messages = result.Messages[1:]
		}
		if started {
			next.record(in.ID, result.Messages)
			t.conversation = next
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
