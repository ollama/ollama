package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/charmbracelet/x/ansi"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/internal/filedata"
	"github.com/ollama/ollama/cmd/tui"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/types/model"
)

const hotkeys = "Shift+Tab  Cycle permissions     Ctrl+R  Switch model\nShift+Enter / Ctrl+J  New line   Ctrl+O  Tool output and approvals\nPgUp       View history          @       Complete a file path\nCtrl+T     Open editor           Ctrl+G  Open diff viewer\n↑ ↓        Prompt history        Tab     Complete a command\nEsc        Stop generation       Ctrl+D twice  Exit"

func (t *taskSession) execute(ctx context.Context, in chatui.Input, sink agent.EventSink, human agent.ApprovalPrompter) (reply chatui.Reply, err error) {
	defer func() { reply.State = t.state() }()
	if in.ThinkingEffort != "" {
		if err := t.setThinkingEffort(in.ThinkingEffort); err != nil {
			return reply, err
		}
	}
	var skill string
	switch command := in.Command.(type) {
	case chatui.InteractiveWork:
		reply.Result, err = command(ctx, human)
		return reply, err
	case chatui.Work:
		reply.Result, err = command.Run(ctx)
		return reply, err
	case chatui.Skill:
		skill, in.Text = command.Name, command.Prompt
	case nil:
		cmd, _ := chatui.SplitCommand(in.Text)
		skill, in.Text = t.skillInvocation(in.Text)
		if skill == "" && strings.HasPrefix(cmd, "/") && len(in.Images) == 0 && !(t.opts.MultiModal && len(filedata.ExtractNames(cmd)) > 0) {
			return reply, fmt.Errorf("unknown command %s. Use /help for commands", cmd)
		}
	default:
		return reply, errors.New("terminal command cannot execute on the session worker")
	}
	err = t.run(ctx, in, sink, human, skill)
	if ctx.Err() == nil {
		reply.RefreshAllocation = t.allocationRefresh()
	}
	return reply, err
}

func (t *taskSession) promptRequest() (api.ChatRequest, error) {
	if t.homePending && t.enabled() {
		return api.ChatRequest{}, errors.New("confirm home folder access first")
	}
	session, opts := t.core()
	return session.ChatRequest(opts, opts.Messages), nil
}

func (t *taskSession) commandPrompt(context.Context, string, string) (reply chatui.Result, err error) {
	req, err := t.promptRequest()
	if err != nil {
		return reply, err
	}
	reply.Action = requestPreview(req)
	return reply, nil
}

func requestPreview(req api.ChatRequest) chatui.Preview {
	budget := agent.NewPromptBudget(0, 0, "", req.Tools, string(req.Format))
	return chatui.Preview{Request: req, Estimate: budget.Estimate(req.Messages)}
}

func (t *taskSession) thinkingArguments() []string {
	args := []string{"show", "hide"}
	if t.opts.NoThinking {
		return args
	}
	args = append(args, "auto")
	if t.opts.ThinkingControls.Valid() {
		for _, v := range t.opts.ThinkingControls.Values {
			args = append(args, fmt.Sprint(v))
		}
	} else {
		args = append(args, "on", "off")
	}
	return args
}

func (t *taskSession) setThinkingEffort(arg string) error {
	switch arg {
	case "auto":
		t.opts.Think = nil
		return nil
	case "on", "off":
		if !t.opts.ThinkingControls.Supports(arg) {
			if arg == "on" {
				arg = "true"
			} else {
				arg = "false"
			}
		}
	}
	return setInteractiveThinking(&t.opts, "think", arg)
}

func (t *taskSession) mcpList() string {
	if len(t.mcp.Tools) == 0 {
		return "No MCP tools available"
	}
	var lines []string
	if !t.enabled() {
		lines = append(lines, "Tools are off")
	}
	for _, tool := range t.mcp.Tools {
		desc := strings.Join(strings.Fields(tui.TerminalText(ansi.Strip(tool.Description()))), " ")
		lines = append(lines, strings.TrimSpace(tool.Name()+"  "+ansi.Truncate(desc, 80, "…")))
	}
	return strings.Join(lines, "\n")
}

func (t *taskSession) commandTools(_ context.Context, _, arg string) (reply chatui.Result, err error) {
	if arg == "" {
		arg = "on"
		if t.enabled() {
			arg = "off"
		}
	}
	reply.Text, err = t.set("tools " + arg)
	if err == nil {
		reply.Text = "Tools " + arg
	}
	return reply, err
}

func (t *taskSession) commandSystem(_ context.Context, name, arg string) (reply chatui.Result, err error) {
	switch arg {
	case "on", "off":
		t.systemOff = arg == "off"
		reply.Text = "Built-in prompt " + arg
	case "":
		if t.homePending && t.enabled() {
			return reply, errors.New("confirm home folder access first")
		}
		_, opts := t.core()
		if name == "/system" {
			reply.Action = chatui.SystemPrompt(opts.SystemPrompt)
		} else {
			reply.Text = opts.SystemPrompt
		}
	default:
		return reply, errors.New("use /system [on|off]")
	}
	return reply, err
}

func (t *taskSession) commandModel(ctx context.Context, _, arg string) (reply chatui.Result, err error) {
	info, name, e := showRunModel(ctx, t.client, arg, "", t.cloudEnabled)
	if e != nil {
		return reply, e
	}
	if !slices.Contains(info.Capabilities, model.CapabilityCompletion) {
		return reply, fmt.Errorf("%s is not a chat model", name)
	}
	remote := info.RemoteHost != "" || info.RemoteModel != "" || modelref.HasExplicitCloudSource(name)
	if remote && !t.cloudEnabled {
		return reply, errors.New("cloud is disabled")
	}
	t.opts.Think = nil
	movingToCloud := !t.cloud && remote
	t.selectModel(ctx, name, info, false)
	reply.Text = "Switched to " + t.modelLabel()
	if !t.opts.MultiModal && slices.ContainsFunc(t.conversation.prompt, func(m api.Message) bool { return len(m.Images) > 0 }) {
		reply.Text += "\nThis model will receive the conversation without attachments."
	}
	if movingToCloud && len(t.conversation.prompt) > 0 {
		reply.Text += "\nYour next message sends this conversation to Ollama Cloud."
	}
	return reply, err
}

func (t *taskSession) chooseReviewer(ctx context.Context, value string) (chatui.Result, error) {
	if err := t.setReviewer(ctx, value); err != nil {
		return chatui.Result{}, err
	}
	if t.enabled() {
		return chatui.Result{Action: chatui.ReviewerSelected{}}, nil
	}
	t.setMode("auto")
	return chatui.Result{Text: t.reviewerStatus()}, nil
}

func (t *taskSession) commandWeb(ctx context.Context, _, arg string) (reply chatui.Result, err error) {
	switch arg {
	case "on":
		t.webSetting = arg
		wasEnabled := t.cloudEnabled
		t.cloudEnabled = taskCloudEnabled(ctx, t.client)
		t.web = t.cloudEnabled && taskSignedIn(ctx, t.client)
		if wasEnabled != t.cloudEnabled {
			t.replaceInventory(modelInventory{})
		}
		if !t.cloudEnabled {
			return reply, errors.New("cloud is disabled")
		}
		if !t.web {
			return reply, errors.New("run ollama signin to use web tools")
		}
	case "off":
		t.webSetting = arg
		t.web = false
	default:
		return reply, errors.New("use /web on or /web off")
	}
	reply.Text = webStatus(t.web)
	return reply, err
}

func webStatus(enabled bool) string {
	if enabled {
		return "Web tools on · queries and URLs go to Ollama Cloud"
	}
	return "Web tools off"
}

func (t *taskSession) commandList(ctx context.Context, _, arg string) (reply chatui.Result, err error) {
	list, e := t.client.List(ctx)
	if e != nil {
		return reply, e
	}
	t.refreshModels(list)
	var names []string
	for _, item := range list.Models {
		if strings.HasPrefix(item.Name, arg) {
			names = append(names, item.Name)
		}
	}
	reply.Text = strings.Join(names, "\n")
	if len(names) == 0 {
		reply.Text = "No matching models"
	}
	return reply, err
}

func (t *taskSession) commandSave(_ context.Context, _, arg string) (reply chatui.Result, err error) {
	req, err := t.promptRequest()
	if err != nil {
		return reply, err
	}
	name, err := taskChatFilename(arg)
	if err != nil {
		return reply, err
	}
	if err := saveChatJSON(t.dir, name, req, t.opts.HideThinking); err != nil {
		return reply, err
	}
	reply.Text = "Saved " + name
	return reply, nil
}

func (t *taskSession) commandLoad(_ context.Context, _, arg string) (chatui.Result, error) {
	messages, text, err := loadChatJSON(t.dir, arg)
	if err != nil {
		return chatui.Result{}, err
	}
	t.replaceConversation(messages)
	return chatui.Result{Text: text, Action: chatui.Load(messages)}, nil
}

func (t *taskSession) replaceConversation(messages []api.Message) {
	t.approvals.ClearScopes()
	t.outputs.Clear()
	t.conversation.load(messages)
}

func (t *taskSession) commandClear(context.Context, string, string) (chatui.Result, error) {
	t.replaceConversation(nil)
	return chatui.Result{Action: chatui.Clear{}}, nil
}

func (t *taskSession) commandCompact(ctx context.Context, _, _ string) (reply chatui.Result, err error) {
	session, opts := t.core()
	if session.Compactor == nil {
		session.Compactor = t.compactor()
	}
	result, err := t.conversation.compact(ctx, session, opts)
	if err != nil {
		return reply, err
	}
	if !result.Compacted {
		reply.Text = agent.CompactionSkippedMessage(result.Reason)
	} else {
		reply.Action = chatui.Compaction{Summary: result.Summary, Stats: result.CompactionStats}
	}
	return reply, nil
}

func (t *taskSession) commandSkills(_ context.Context, _, arg string) (reply chatui.Result, err error) {
	key, source := chatui.SplitCommand(arg)
	if key != "import" || (source != "codex" && source != "claude") {
		return reply, errors.New("use /skills import codex or /skills import claude")
	}
	result, err := agent.ImportSkills(source)
	if err != nil {
		return reply, err
	}
	t.skills = nil
	if t.enabled() && !t.homePending {
		t.loadSkills()
	}
	reply.Text = fmt.Sprintf("Imported %d skills · %d already present", len(result.Imported), len(result.Existing))
	for _, failure := range result.Failures {
		reply.Text += fmt.Sprintf("\nSkipped %s · %v", failure.Name, failure.Err)
	}
	return reply, nil
}

func skillDescription(text string) string {
	return ansi.Truncate(tui.TerminalText(strings.Join(strings.Fields(text), " ")), 56, "…")
}

func (t *taskSession) skillList() chatui.Local {
	if !t.enabled() || t.skills == nil {
		return textResult("No skills available")
	}
	skills, diagnostics := t.skills.List(), t.skills.Diagnostics()
	if len(skills) == 0 && len(diagnostics) == 0 {
		return textResult("No skills available")
	}
	return chatui.Local{Run: func(s chatui.Snapshot) chatui.Result {
		var lines []string
		for _, sk := range skills {
			line := "/" + sk.Name + "  " + skillDescription(sk.Description)
			if s.Width > 0 {
				line = ansi.Truncate(line, s.Width, "…")
			}
			lines = append(lines, line)
		}
		for _, e := range diagnostics {
			lines = append(lines, e.Error())
		}
		return chatui.Result{Text: strings.Join(lines, "\n")}
	}}
}

func (t *taskSession) modelFields() map[string]chatui.Local {
	info := fmt.Sprintf("%s · %s %s · %d tokens\n%v", t.modelLabel(), t.info.Details.Family, t.info.Details.ParameterSize, t.window, t.info.Capabilities)
	fields := map[string]chatui.Local{
		"info": textResult(info), "license": textResult(t.info.License), "modelfile": textResult(t.info.Modelfile),
		"parameters": textResult(t.info.Parameters), "system": textResult(t.opts.System), "template": textResult(t.info.Template),
	}
	if len(t.opts.Options) > 0 {
		p, err := json.MarshalIndent(t.opts.Options, "", "  ")
		if err != nil {
			fields["parameters"] = localAction(chatui.Notice(err.Error()))
		} else {
			fields["parameters"] = textResult(strings.TrimSpace(t.info.Parameters + "\n" + string(p)))
		}
	}
	return fields
}

func (t *taskSession) setUsage() string {
	var b strings.Builder
	writeSetUsage(&b, t.opts.ThinkingControls, t.opts.NoThinking)
	return b.String() + "  /set tools on|off      Toggle tools"
}

func (t *taskSession) set(arg string) (string, error) {
	key, value := chatui.SplitCommand(arg)
	switch key {
	case "system":
		t.systemSet = true
		t.opts.System = strings.TrimSuffix(strings.TrimPrefix(value, "\"\"\""), "\"\"\"")
	case "parameter":
		name, raw := chatui.SplitCommand(value)
		if raw == "" {
			return "", errors.New("use /set parameter <name> <value>")
		}
		params, err := api.FormatParams(map[string][]string{name: strings.Fields(raw)})
		if err != nil {
			return "", err
		}
		if t.opts.Options == nil {
			t.opts.Options = map[string]any{}
		}
		maps.Copy(t.opts.Options, params)
	case "format":
		if value != "json" {
			return "", errors.New("use /set format json")
		}
		t.opts.Format = "json"
	case "noformat":
		t.opts.Format = ""
	case "think", "nothink":
		if err := setInteractiveThinking(&t.opts, key, value); err != nil {
			return "", err
		}
	case "tools":
		if value != "on" && value != "off" {
			return "", errors.New("use /set tools on or /set tools off")
		}
		t.toolsOff = value == "off"
	default:
		return "", fmt.Errorf("unknown setting %q", key)
	}
	if t.enabled() && !t.homePending {
		t.loadSkills()
	}
	return "Updated " + key, nil
}

func (t *taskSession) skillInvocation(text string) (string, string) {
	if !t.enabled() || t.skills == nil {
		return "", text
	}
	offset := 0
	for _, field := range strings.Fields(text) {
		start := offset + strings.Index(text[offset:], field)
		offset = start + len(field)
		name, ok := strings.CutPrefix(field, "/")
		if !ok || name == "" {
			continue
		}
		if _, err := t.skills.Load(name); err != nil {
			continue
		}
		before, after := text[:start], text[offset:]
		prompt := strings.TrimSpace(before + strings.TrimLeft(after, " \t"))
		return name, skillPrompt(name, prompt)
	}
	return "", text
}

func skillPrompt(name, text string) string {
	if text == "" {
		return "The " + name + " skill is loaded. Follow its instructions for this request."
	}
	return text
}
