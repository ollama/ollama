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

var taskCommands = []string{"/help", "/model", "/local", "/cloud", "/reviewer", "/clear", "/new", "/compact", "/think", "/tools", "/system", "/prompt", "/copy", "/save", "/load", "/list", "/show", "/set", "/skills", "/web", "/hotkeys", "/bye", "/exit", "/quit", "/?"}

const taskHelp = "/model   /local   /cloud     Switch models and keep the conversation\n/reviewer   /web   /skills   Choose how tools run\n/save   /load   /list        Save or load conversations as Ollama models\n/clear   /compact   /copy    Manage this conversation\n/think   /tools     /system  Adjust thinking, tools and instructions\n/prompt                      Inspect messages and tools\n/set   /show   /hotkeys      Settings, model details and shortcuts\n/bye                         Exit Ollama"
const showHelp = "/show info | license | modelfile | parameters | system | template | prompt | privacy"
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
	switch cmd {
	case "/?", "/help":
		switch strings.TrimPrefix(arg, "/") {
		case "set":
			reply.Text, err = t.set("")
		case "show":
			reply.Text = showHelp
		case "shortcuts", "shortcut":
			reply.Text = hotkeys
		default:
			reply.Text = taskHelp
		}
	case "/prompt":
		if t.homePending && t.enabled() {
			return reply, errors.New("confirm home folder access first")
		}
		session, opts := t.core()
		req := session.ChatRequest(opts, opts.Messages)
		reply.Preview = &req
		reply.Estimate = agent.NewPromptBudget(t.window, 0, opts.SystemPrompt, req.Tools, opts.Format).Estimate(opts.Messages)
	case "/think":
		if t.opts.NoThinking {
			return reply, fmt.Errorf("%q does not support thinking", t.opts.Model)
		}
		switch arg {
		case "":
			reply.Picker = "/think"
			reply.Items = []tui.SelectItem{{Name: "auto", Description: "Use the model default"}}
			if t.opts.ThinkingControls.Valid() {
				for _, v := range t.opts.ThinkingControls.Values {
					reply.Items = append(reply.Items, tui.SelectItem{Name: fmt.Sprint(v)})
				}
			} else {
				reply.Items = append(reply.Items, tui.SelectItem{Name: "on"}, tui.SelectItem{Name: "off"})
			}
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
		if arg != "" {
			reply.Text = "Thinking " + arg
		}
	case "/tools":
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
	case "/system":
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
	case "/hotkeys":
		reply.Text = hotkeys
	case "/model", "/local", "/cloud", "/load":
		if cmd == "/cloud" && !t.cloudEnabled {
			return reply, errors.New("cloud is disabled")
		}
		if arg == "" {
			return t.modelPicker(cmd)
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
		if cmd != "/load" {
			// Include the old model's saved messages exactly once in future saves.
			t.opts.Messages = append(slices.Clone(t.opts.LoadedMessages), t.opts.Messages...)
			t.opts.LoadedMessages = nil
		}
		t.opts.Think = nil
		movingToCloud := !t.cloud && remote
		t.selectModel(ctx, name, info, cmd == "/load")
		if cmd == "/load" {
			reply.Loaded = append([]api.Message{}, t.messages...)
			reply.Text = fmt.Sprintf("Loaded %s · %d messages", name, len(t.messages))
		} else {
			reply.Text = "Switched to " + agent.InteractiveModelID(name, remote)
		}
		if movingToCloud && len(t.messages) > 0 {
			reply.Text += "\nYour next message sends this conversation to Ollama Cloud."
		}
	case "/reviewer":
		key, value := splitTaskCommand(arg)
		switch key {
		case "":
			reply.Text = "Approval mode: " + t.approvals.Mode().String()
			if name := t.reviewer(); name != "" {
				reply.Text += " · reviewer " + name
			} else {
				reply.Text += " · Ask until a reviewer is available"
			}
			reply.Text += "\n/reviewer ask | auto | full | model <name> | default"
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
			if value == "" {
				return t.modelPicker("/reviewer model")
			}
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
		if key != "" && reply.Picker == "" {
			reply.Text = "Approval mode: " + t.approvals.Mode().String()
			if t.approvals.Mode() == agent.ApprovalModeAuto {
				if id := t.reviewer(); id != "" {
					reply.Text += " · " + id
				} else {
					reply.Text += " · Ask until a reviewer is available"
				}
			}
		}
	case "/show":
		reply.Text, err = t.show(arg)
	case "/set":
		reply.Text, err = t.set(arg)
	case "/web":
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
	case "/list":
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
	case "/save":
		if !model.ParseName(arg).IsValid() || arg == "" || strings.ContainsAny(arg, " \n\t") {
			return reply, errors.New("use /save <model>")
		}
		req := NewCreateRequest(arg, t.opts)
		// An empty create request would inherit the source model's conversation.
		if len(req.Messages) == 0 {
			return reply, errors.New("no conversation to save")
		}
		err = t.client.Create(ctx, req, func(api.ProgressResponse) error { return nil })
		if err == nil {
			t.replaceInventory(modelInventory{})
			reply.Text = "Saved " + arg
		}
	case "/clear", "/new":
		t.approvals.ClearScopes()
		t.messages = nil
		t.opts.Messages = nil
		t.opts.LoadedMessages = nil
		reply.Clear = true
	case "/compact":
		if len(t.messages) == 0 {
			return reply, errors.New("no messages to compact")
		}
		keep := 0
		c := agent.SimpleCompactor{Client: t.client, Options: agent.CompactionOptions{ContextWindowTokens: t.window}}
		result, e := c.MaybeCompact(ctx, agent.CompactionRequest{Model: t.opts.Model, Messages: t.messages, Options: t.opts.Options, Force: true, KeepUserTurns: &keep})
		if e != nil {
			return reply, e
		}
		if result.Compacted {
			t.messages = result.Messages
			reply.Text = "Context compacted"
		} else {
			reply.Text = agent.CompactionSkippedMessage(result.Reason)
		}
	case "/skills":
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
	default:
		if name, prompt := t.skillInvocation(in.Text); name != "" {
			in.Text = prompt
			return reply, t.run(ctx, in, sink, human, name)
		}
		return reply, fmt.Errorf("unknown command %s. Use /help for commands", cmd)
	}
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

// Skills can be invoked at the cursor as well as at the start of a prompt.
// Reserved command names are removed when loading the catalog.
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
