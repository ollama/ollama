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
	"github.com/ollama/ollama/cmd/tui"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/types/model"
)

func (t *taskSession) execute(ctx context.Context, in chatui.Input, sink agent.EventSink, human agent.ApprovalPrompter) (reply chatui.Reply, err error) {
	defer func() {
		reply.State = t.state()
		if errors.Is(err, errUntrusted) {
			reply.Action, err = chatui.Exit{}, nil
		}
	}()
	if in.ThinkingEffort != "" {
		if err := t.setThinkingEffort(in.ThinkingEffort); err != nil {
			return reply, err
		}
	}
	var skill string
	switch command := in.Command.(type) {
	case chatui.Work:
		enabled, skills := t.enabled(), t.skills
		reply.Result, err = command.Run(ctx)
		if err == nil && (enabled != t.enabled() || skills != t.skills) {
			prompter, _ := human.(chatui.TrustPrompter)
			err = t.loadSkills(ctx, prompter)
		}
		return reply, err
	case chatui.Skill:
		skill, in.Text = command.Name, command.Prompt
	case nil:
		skill, in.Text = t.skillInvocation(in.Text)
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

// thinkingLevels returns what the model can be set to, and what it does by itself if that's known.
func (t *taskSession) thinkingLevels() (levels []string, usual string) {
	controls := t.opts.ThinkingControls
	if t.opts.NoThinking {
		return nil, ""
	}
	if !controls.Valid() {
		return []string{"auto", "on", "off"}, ""
	}
	for _, value := range controls.Values {
		if level := t.levelName(value); !slices.Contains(levels, level) {
			levels = append(levels, level)
		}
	}
	return levels, t.levelName(controls.Default)
}

func (t *taskSession) levelName(value any) string {
	switch {
	case value == true:
		return "on"
	case value == false, t.opts.ThinkingControls.Supports(false) && (value == "none" || value == "off"): // It's the same.
		return "off"
	}
	return fmt.Sprint(value)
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

func (t *taskSession) commandTools(_ context.Context, _, arg string) (reply chatui.Result, err error) {
	if arg == "" {
		arg = "on"
		if t.enabled() {
			arg = "off"
		}
	}
	reply.Text, err = t.set("tools " + arg)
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
		return "Web tools on"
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
	if len(t.conversation.prompt) == 0 {
		return chatui.Result{Text: "Nothing to compact yet"}, nil
	}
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
	reply.Text = fmt.Sprintf("Imported %d skills", len(result.Imported))
	if len(result.Imported) == 1 {
		reply.Text = "Imported 1 skill"
	}
	if n := len(result.Existing); n > 0 {
		reply.Text += fmt.Sprintf(" (%d already present)", n)
	}
	for _, failure := range result.Failures {
		reply.Text += fmt.Sprintf("\nSkipped %s (%v)", failure.Name, failure.Err)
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
		width := 18
		for _, sk := range skills {
			width = max(width, len(sk.Name)+1)
		}
		for _, sk := range skills {
			line := fmt.Sprintf("%-*s  %s", width, "/"+sk.Name, skillDescription(sk.Description))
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

func (t *taskSession) modelInfo() string {
	rows := [][2]string{
		{"Model", t.modelLabel()},
		{"Family", t.info.Details.Family},
		{"Parameters", t.info.Details.ParameterSize},
		{"Quantization", t.info.Details.QuantizationLevel},
	}
	if t.window > 0 {
		rows = append(rows, [2]string{"Context", fmt.Sprintf("%dK", t.window/1024)})
	}
	var abilities []string
	for _, c := range t.info.Capabilities {
		abilities = append(abilities, c.String())
	}
	rows = append(rows, [2]string{"Can do", strings.Join(abilities, ", ")})
	var lines []string
	for _, row := range rows {
		if row[1] != "" {
			lines = append(lines, fmt.Sprintf("%-14s%s", row[0], tui.TerminalText(row[1])))
		}
	}
	return strings.Join(lines, "\n")
}

func (t *taskSession) modelFields() map[string]chatui.Local {
	fields := map[string]chatui.Local{
		"info": textResult(t.modelInfo()), "license": textResult(t.info.License), "modelfile": textResult(t.info.Modelfile),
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
	return b.String() + "  /set width <columns>   Set how wide text gets, or full\n  /set tools on|off      Toggle tools"
}

// set changes a setting and says what it is now.
func (t *taskSession) set(arg string) (string, error) {
	key, value := chatui.SplitCommand(arg)
	text := "Updated " + key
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
		text = parameterText(name, params[name])
	case "format":
		if value != "json" {
			return "", errors.New("use /set format json")
		}
		t.opts.Format, text = "json", "JSON on"
	case "noformat":
		t.opts.Format, text = "", "JSON off"
	case "think", "nothink":
		if err := setInteractiveThinking(&t.opts, key, value); err != nil {
			return "", err
		}
		text = "Thinking " + t.levelName(t.opts.Think.Value)
	case "tools":
		if value != "on" && value != "off" {
			return "", errors.New("use /set tools on or /set tools off")
		}
		t.toolsOff, text = value == "off", "Tools "+value
	default:
		return "", fmt.Errorf("unknown setting %q", key)
	}
	return text, nil
}

// parameterText is a parameter with its value, such as Temperature 0.8.
func parameterText(name string, value any) string {
	switch v := value.(type) {
	case []string:
		value = strings.Join(v, ", ")
	case *bool:
		value = *v
	}
	name = strings.ReplaceAll(name, "_", " ")
	return fmt.Sprint(strings.ToUpper(name[:1]), name[1:], " ", value)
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
