package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/internal/filedata"
	"github.com/ollama/ollama/cmd/tui"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/types/model"
)

const hotkeys = "Shift+Tab  Cycle permissions     Ctrl+R  Switch model\nCtrl+J     New line              Ctrl+O  Expand tool output\nPgUp       View history          @       Complete a file path\nCtrl+T     Open editor           Ctrl+G  Open diff viewer\n↑ ↓        Prompt history        Tab     Complete a command\nEsc        Stop generation       Ctrl+D twice  Exit"

func splitTaskCommand(text string) (string, string) {
	text = strings.TrimSpace(text)
	i := strings.IndexAny(text, " \n\t")
	if i < 0 {
		return text, ""
	}
	return text[:i], strings.TrimSpace(text[i:])
}

func (t *taskSession) execute(ctx context.Context, in chatui.Input, sink agent.EventSink, human agent.ApprovalPrompter) (reply chatui.Reply, err error) {
	defer func() { reply.State = t.state() }()
	cmd, arg := splitTaskCommand(in.Text)
	if !strings.HasPrefix(cmd, "/") || len(in.Images) > 0 || t.opts.MultiModal && len(filedata.ExtractNames(cmd)) > 0 {
		name, prompt := t.skillInvocation(in.Text)
		in.Text = prompt
		return reply, t.run(ctx, in, sink, human, name)
	}
	for _, c := range t.commands() {
		if c.name != cmd && !slices.Contains(c.aliases, cmd) {
			continue
		}
		if c.picker != nil && arg == c.pickerArg {
			picker, err := c.picker(c.pickerCommand(c.name))
			if err != nil {
				return reply, err
			}
			return chatui.Reply{Action: picker}, nil
		}
		if c.run == nil {
			return reply, fmt.Errorf("use %s without arguments", cmd)
		}
		return c.run(ctx, c.name, arg)
	}
	if name, prompt := t.skillInvocation(in.Text); name != "" {
		in.Text = prompt
		return reply, t.run(ctx, in, sink, human, name)
	}
	return reply, fmt.Errorf("unknown command %s. Use /help for commands", cmd)
}

func (t *taskSession) commandPrompt(context.Context, string, string) (reply chatui.Reply, err error) {
	if t.homePending && t.enabled() {
		return reply, errors.New("confirm home folder access first")
	}
	session, opts := t.core()
	req := session.ChatRequest(opts, opts.Messages)
	estimate := agent.NewPromptBudget(t.window, 0, opts.SystemPrompt, req.Tools, opts.Format).Estimate(opts.Messages)
	reply.Action = chatui.Preview{Request: req, Estimate: estimate}
	return reply, nil
}

func (t *taskSession) thinkPicker(cmd string) (chatui.Picker, error) {
	if t.opts.NoThinking {
		return chatui.Picker{}, fmt.Errorf("%q does not support thinking", t.opts.Model)
	}
	items := []tui.SelectItem{{Name: "auto", Description: "Use the model default"}}
	if t.opts.ThinkingControls.Valid() {
		for _, v := range t.opts.ThinkingControls.Values {
			items = append(items, tui.SelectItem{Name: fmt.Sprint(v)})
		}
	} else {
		items = append(items, tui.SelectItem{Name: "on"}, tui.SelectItem{Name: "off"})
	}
	return chatui.Picker{Command: cmd, Title: "Thinking mode", Items: items}, nil
}

func (t *taskSession) commandThink(_ context.Context, _, arg string) (reply chatui.Reply, err error) {
	if t.opts.NoThinking {
		return reply, fmt.Errorf("%q does not support thinking", t.opts.Model)
	}
	switch arg {
	case "auto", "default":
		t.opts.Think = nil
		t.opts.HideThinking = true
	default:
		switch arg {
		case "on":
			arg = "true"
		case "off":
			arg = "false"
		}
		if err = setInteractiveThinking(&t.opts, "think", arg); err != nil {
			return reply, err
		}
		t.opts.HideThinking = arg == "false"
	}
	reply.Text = "Thinking " + arg
	return reply, nil
}

func (t *taskSession) commandTools(_ context.Context, _, arg string) (reply chatui.Reply, err error) {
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

func (t *taskSession) commandSystem(_ context.Context, _, arg string) (reply chatui.Reply, err error) {
	switch arg {
	case "on", "off":
		t.systemOff = arg == "off"
		reply.Text = "Built-in prompt " + arg
	case "":
		reply.Text, err = t.show("prompt")
		if reply.Text == "" && err == nil {
			reply.Text = "No system prompt"
		}
	default:
		return reply, errors.New("use /system [on|off]")
	}
	return reply, err
}

func (t *taskSession) commandModel(ctx context.Context, cmd, arg string) (reply chatui.Reply, err error) {
	if cmd == "/cloud" && !t.cloudEnabled {
		return reply, errors.New("cloud is disabled")
	}
	name := agent.ModelID(arg)
	if cmd == "/cloud" || cmd == "/local" {
		ref, e := modelref.ParseRef(name)
		if e != nil {
			return reply, e
		}
		name = ref.Base + ":" + cmd[1:]
	}
	if modelref.HasExplicitCloudSource(name) && !t.cloudEnabled {
		return reply, errors.New("cloud is disabled")
	}
	info, e := t.client.Show(ctx, &api.ShowRequest{Model: name})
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
	if cmd == "/local" && remote {
		return reply, fmt.Errorf("%s is a cloud model", name)
	}
	t.opts.Think = nil
	movingToCloud := !t.cloud && remote
	t.selectModel(ctx, name, info, cmd == "/load")
	if cmd == "/load" {
		reply.Action = chatui.Load(slices.Clone(t.conversation.prompt))
		reply.Text = fmt.Sprintf("Loaded %s · %d messages", name, len(t.conversation.prompt))
	} else {
		reply.Text = "Switched to " + agent.InteractiveModelID(name, remote)
	}
	if movingToCloud && len(t.conversation.prompt) > 0 {
		reply.Text += "\nYour next message sends this conversation to Ollama Cloud."
	}
	return reply, err
}

func (t *taskSession) commandReviewer(ctx context.Context, _, arg string) (reply chatui.Reply, err error) {
	key, value := splitTaskCommand(arg)
	switch key {
	case "":
	case "cycle":
		if !t.enabled() {
			return reply, errors.New("tools are off")
		}
		t.approvals.Cycle(t.reviewer() != "")
		return reply, nil
	case "ask", "auto", "full":
		t.setMode(key)
	case "default":
		t.override = ""
	case "model":
		if value == "default" {
			t.override = ""
			break
		}
		id, e := t.resolveReviewer(ctx, value)
		if e != nil {
			return reply, e
		}
		t.override = id
		t.setMode("auto")
	default:
		return reply, errors.New("use /reviewer ask | auto | full | model <name> | default")
	}
	reviewer := t.reviewer()
	mode := t.approvals.EffectiveMode(reviewer != "")
	reply.Text = "Approval mode: " + mode.String()
	if mode == agent.ApprovalModeAuto || key == "" && reviewer != "" {
		reply.Text += " · reviewer " + reviewer
	} else if mode == agent.ApprovalModeReview && t.approvals.Mode() == agent.ApprovalModeAuto {
		reply.Text += " · Auto resumes when a reviewer is available"
	}
	if key == "" {
		reply.Text += "\n/reviewer ask | auto | full | model <name> | default"
	}
	return reply, err
}

func (t *taskSession) commandWeb(ctx context.Context, _, arg string) (reply chatui.Reply, err error) {
	switch arg {
	case "on":
		wasEnabled := t.cloudEnabled
		t.cloudEnabled, t.web = taskCloudAccess(ctx, t.client)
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
		t.web = false
	case "":
	default:
		return reply, errors.New("use /web on or /web off")
	}
	reply.Text = "Web tools off"
	if t.web {
		reply.Text = "Web tools on · queries and URLs go to Ollama Cloud"
	}
	return reply, err
}

func (t *taskSession) commandList(ctx context.Context, _, arg string) (reply chatui.Reply, err error) {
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

func (t *taskSession) commandSave(ctx context.Context, _, arg string) (reply chatui.Reply, err error) {
	if !model.ParseName(arg).IsValid() || arg == "" || strings.ContainsAny(arg, " \n\t") {
		return reply, errors.New("use /save <model>")
	}
	req, err := t.conversation.createRequest(arg, t.opts)
	if err != nil {
		return reply, err
	}
	err = t.client.Create(ctx, req, func(api.ProgressResponse) error { return nil })
	if err == nil {
		t.replaceInventory(modelInventory{})
		reply.Text = "Saved " + arg
	}
	return reply, err
}

func (t *taskSession) commandClear(context.Context, string, string) (reply chatui.Reply, err error) {
	t.approvals.ClearScopes()
	t.conversation = taskConversation{}
	reply.Action = chatui.Clear{}
	return reply, err
}

func (t *taskSession) commandCompact(ctx context.Context, _, _ string) (reply chatui.Reply, err error) {
	compactor := &agent.SimpleCompactor{Client: t.client, Options: agent.CompactionOptions{ContextWindowTokens: t.window}}
	reply.Text, err = t.conversation.compact(ctx, compactor, t.opts)
	return reply, err
}

func (t *taskSession) commandSkills(_ context.Context, _, arg string) (reply chatui.Reply, err error) {
	if arg != "" {
		key, source := splitTaskCommand(arg)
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
	var lines []string
	if t.enabled() && t.skills != nil {
		for _, sk := range t.skills.List() {
			lines = append(lines, "/"+sk.Name+"  "+sk.Description)
		}
		for _, e := range t.skills.Diagnostics() {
			lines = append(lines, e.Error())
		}
	}
	if len(lines) == 0 {
		lines = append(lines, "No skills available")
	}
	reply.Text = strings.Join(lines, "\n")
	return reply, err
}

func (t *taskSession) show(field string) (string, error) {
	switch field {
	case "info":
		return fmt.Sprintf("%s · %s %s · %d tokens\n%v", t.state().Model, t.info.Details.Family, t.info.Details.ParameterSize, t.window, t.info.Capabilities), nil
	case "license":
		return t.info.License, nil
	case "parameters":
		p, err := json.MarshalIndent(t.opts.Options, "", "  ")
		if len(t.opts.Options) == 0 {
			return t.info.Parameters, nil
		}
		return strings.TrimSpace(t.info.Parameters + "\n" + string(p)), err
	case "modelfile":
		return t.info.Modelfile, nil
	case "template":
		return t.info.Template, nil
	case "system":
		return t.opts.System, nil
	case "privacy":
		return t.privacy(), nil
	case "prompt":
		if t.homePending && t.enabled() {
			return "", errors.New("confirm home folder access first")
		}
		_, opts := t.core()
		return opts.SystemPrompt, nil
	}
	return showHelp, nil
}

func (t *taskSession) set(arg string) (string, error) {
	key, value := splitTaskCommand(arg)
	switch key {
	case "system":
		t.opts.System = strings.TrimSuffix(strings.TrimPrefix(value, "\"\"\""), "\"\"\"")
	case "parameter":
		name, raw := splitTaskCommand(value)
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
	case "verbose", "quiet":
		t.verbose = key == "verbose"
	case "history", "nohistory":
		t.history = key == "history"
	case "wordwrap", "nowordwrap":
		t.opts.WordWrap = key == "wordwrap"
	case "think", "nothink":
		if err := setInteractiveThinking(&t.opts, key, value); err != nil {
			return "", err
		}
		t.opts.HideThinking = key == "nothink"
	case "tools":
		if value != "on" && value != "off" {
			return "", errors.New("use /set tools on or /set tools off")
		}
		t.toolsOff = value == "off"
	default:
		var b strings.Builder
		writeSetUsage(&b, t.opts.ThinkingControls, t.opts.NoThinking)
		return b.String() + "  /set tools on|off      Toggle tools", nil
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
		if prompt == "" {
			prompt = "The " + name + " skill is loaded. Follow its instructions for this request."
		}
		return name, prompt
	}
	return "", text
}
