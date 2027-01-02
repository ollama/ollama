package cmd

import (
	"context"
	"fmt"
	"runtime"
	"strconv"
	"strings"

	"github.com/ollama/ollama/agent"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/internal/modelref"
)

var (
	showFields = []string{"info", "license", "modelfile", "parameters", "system", "template", "prompt", "privacy"}
	showHelp   = "/show " + strings.Join(showFields, " | ")
)

type (
	taskHandler  func(context.Context, string, string) (chatui.Result, error)
	taskResolver = func(string, string) chatui.Invocation
)

func work(handler taskHandler) taskResolver {
	return func(name, arg string) chatui.Invocation {
		return chatui.Work{Run: func(ctx context.Context) (chatui.Result, error) {
			return handler(ctx, name, arg)
		}}
	}
}

func picker(open func(string) (chatui.Picker, error), now func(chatui.Snapshot) chatui.Result, invocation string) chatui.Local {
	return chatui.Local{Run: now, WhenIdle: &chatui.Work{Opens: true, Run: func(context.Context) (chatui.Result, error) {
		result, err := open(invocation)
		return chatui.Result{Action: result}, err
	}}}
}

func textResult(text string) chatui.Local {
	return chatui.Local{Run: func(chatui.Snapshot) chatui.Result { return chatui.Result{Text: text} }}
}

func localAction(action chatui.ReplyAction) chatui.Local {
	return chatui.Local{Run: func(chatui.Snapshot) chatui.Result { return chatui.Result{Action: action} }}
}

func (t *taskSession) commands() chatui.Catalog {
	// Resolve runs on the UI thread. Capture model capabilities and read-only
	// command output here, while the session belongs to the worker.
	levels, usual := t.thinkingLevels()
	setUsage := t.setUsage()
	models := t.pickerNow("/model", pickModel, t.opts.Model)
	model := func(name, arg string) chatui.Invocation {
		if arg == "" {
			return picker(t.modelPicker, models, name)
		}
		return work(t.commandModel)(name, arg)
	}
	commands := chatui.Catalog{
		{Name: "/help", Aliases: []string{"/?", "/hotkeys"}, Description: "Show commands and keys"},
		{Name: "/model", Description: "Switch models and keep the conversation", Resolve: model},
		{
			Name: "/reviewer", Description: "Set permissions or choose a reviewer", Arguments: []string{"model", "ask", "auto", "full", "default"},
			Resolve: t.reviewerRoute(),
		},
		{Name: "/clear", Aliases: []string{"/new"}, Description: "Clear this conversation", Resolve: withoutArgs(func(name, arg string) chatui.Invocation {
			clear := work(t.commandClear)(name, arg).(chatui.Work)
			clear.Opens = true // Its own line would be all that's left on screen.
			return clear
		})},
		{Name: "/compact", Description: "Summarize older messages", Resolve: withoutArgs(func(name, arg string) chatui.Invocation {
			compact := work(t.commandCompact)(name, arg).(chatui.Work)
			compact.Doing = "Compacting"
			return compact
		})},
		{Name: "/think", Description: "Set how much the model thinks", Arguments: levels, Resolve: func(name, arg string) chatui.Invocation {
			return chatui.ThinkingLevel(name, arg, levels, usual)
		}},
		{Name: "/tools", Description: "Toggle tools", Arguments: []string{"on", "off"}, Resolve: work(t.commandTools)},
		{Name: "/system", Description: "Show or toggle the built-in prompt", Arguments: []string{"on", "off"}, Resolve: inspectRequest(t.commandSystem)},
		{Name: "/prompt", Description: "Inspect the request and tools", Resolve: withoutArgs(inspectRequest(t.commandPrompt))},
		{Name: "/copy", Description: "Copy the last answer", Resolve: withoutArgs(func(_, _ string) chatui.Invocation { return localAction(chatui.CopyAnswer{}) })},
		{Name: "/save", Description: saveChatHelp, Resolve: work(t.commandSave)},
		{Name: "/load", Description: loadChatHelp, Resolve: work(t.commandLoad)},
		{Name: "/list", Description: "List models", Resolve: work(t.commandList)},
		{Name: "/show", Description: "Show model details", Arguments: showFields, Resolve: t.showRoute()},
		{Name: "/set", Description: "Change settings", Arguments: []string{
			"system", "parameter", "format json", "noformat", "verbose", "quiet",
			"history", "nohistory", "wordwrap", "nowordwrap", "width 120", "width full", "think", "nothink", "tools on", "tools off",
		}, Resolve: t.setRoute(setUsage)},
		{Name: "/skills", Description: "List or import skills", Arguments: []string{"import codex", "import claude"}, Resolve: readOrWork(t.skillList(), t.commandSkills)},
		{Name: "/web", Description: "Manage web tools", Arguments: []string{"on", "off"}, Resolve: readOrWork(textResult(webStatus(t.web)), t.commandWeb)},
		{Name: "/bye", Aliases: []string{"/exit", "/quit"}, Description: "Exit Ollama", Resolve: withoutArgs(func(_, _ string) chatui.Invocation {
			return localAction(chatui.Exit{})
		})},
	}
	commands[0].Resolve = helpRoute(helpText(commands), setUsage)
	return commands
}

func inspectRequest(handler taskHandler) taskResolver {
	return func(name, arg string) chatui.Invocation {
		idle := chatui.Work{Opens: arg == "", Run: func(ctx context.Context) (chatui.Result, error) {
			return handler(ctx, name, arg)
		}}
		if arg != "" {
			return idle
		}
		return chatui.Local{WhenIdle: &idle, Run: func(s chatui.Snapshot) chatui.Result {
			if s.Request == nil {
				return chatui.Result{Action: chatui.Notice("No active model request.")}
			}
			if name == "/system" {
				var system string
				if messages := s.Request.Messages; len(messages) > 0 && messages[0].Role == "system" {
					system = messages[0].Content
				}
				return chatui.Result{Action: chatui.SystemPrompt(system)}
			}
			return chatui.Result{Action: requestPreview(*s.Request)}
		}}
	}
}

func (t *taskSession) commandSet(_ context.Context, _, arg string) (chatui.Result, error) {
	text, err := t.set(arg)
	return chatui.Result{Text: text}, err
}

const reviewerUsage = "/reviewer ask | auto | full | model <name> | default"

func reviewerStatus(mode, effective agent.ApprovalMode, reviewer string, usage bool) string {
	text := "Approval mode: " + effective.String()
	if effective == agent.ApprovalModeAuto || usage && reviewer != "" {
		text += "   reviewer " + reviewer
	} else if effective == agent.ApprovalModeReview && mode == agent.ApprovalModeAuto {
		text += ". Auto resumes when a reviewer is available."
		if usage {
			text += fmt.Sprintf("\nLocal models default to Ask below %s parameters or %dK allocated context.",
				format.HumanNumber(agent.LocalReviewerMinParameters), agent.LocalReviewerMinContext/1024)
		}
	}
	if usage {
		if effective == agent.ApprovalModeReview {
			text += "\nAsk allows ordinary edits in the working directory and asks before shell commands."
		}
		text += "\n" + reviewerUsage
	}
	return text
}

func (t *taskSession) reviewerStatus() string {
	r := t.reviewer()
	return reviewerStatus(t.approvals.Mode(), t.approvals.EffectiveMode(r != ""), r, false)
}

func helpText(commands chatui.Catalog) string {
	var b strings.Builder
	for _, cmd := range commands {
		fmt.Fprintf(&b, "%-18s  %s\n", strings.Join(append([]string{cmd.Name}, cmd.Aliases...), " "), cmd.Description)
	}
	b.WriteString("\n")
	for _, key := range [][2]string{
		{"@", "Add a file"},
		{"↑ ↓", "Go through past prompts"},
		{"Shift+Tab", "Switch between ask, auto and full"},
		{"Esc", "Stop the answer"},
		{"Esc twice", "Edit your last message"},
		{"Ctrl+J", "Start a new line"},
		{"Ctrl+O", "Open the full conversation, with output and thinking"},
		{"Ctrl+T", "Show or hide thinking"},
		{"Ctrl+G", "Write in your editor"},
		{"Ctrl+V", "Paste an image"},
		{"Ctrl+R", "Switch models"},
		{"Ctrl+Z", "Pause, then fg to come back"},
		{"Ctrl+D twice", "Exit"},
	} {
		if key[0] == "Ctrl+Z" && runtime.GOOS == "windows" {
			continue
		}
		fmt.Fprintf(&b, "%-18s  %s\n", key[0], key[1])
	}
	return strings.TrimSuffix(b.String(), "\n")
}

func helpRoute(help, setUsage string) taskResolver {
	return func(_, arg string) chatui.Invocation {
		switch strings.TrimPrefix(arg, "/") {
		case "set":
			return textResult(setUsage)
		case "show":
			return textResult(showHelp)
		}
		return textResult(help)
	}
}

func (t *taskSession) reviewerRoute() taskResolver {
	enabled := t.enabled()
	localDefault := enabled && !t.cloud && t.override == ""
	reviewers := t.pickerNow("/reviewer model", pickReviewer, t.reviewer())
	disabledStatus := reviewerStatus(t.approvals.Mode(), t.approvals.EffectiveMode(t.reviewer() != ""), t.reviewer(), true)
	return func(name, arg string) chatui.Invocation {
		switch arg {
		case "":
			local := chatui.Local{Run: func(s chatui.Snapshot) chatui.Result {
				if enabled {
					return chatui.Result{Text: reviewerStatus(s.Mode, s.EffectiveMode, s.Reviewer, true)}
				}
				return chatui.Result{Text: disabledStatus}
			}}
			if localDefault {
				local.WhenIdle = &chatui.Work{Run: func(ctx context.Context) (chatui.Result, error) {
					t.checkAllocation(ctx)
					r := t.reviewer()
					return chatui.Result{Text: reviewerStatus(t.approvals.Mode(), t.approvals.EffectiveMode(r != ""), r, true)}, nil
				}}
			}
			return local
		case "model":
			return picker(t.reviewerPicker, reviewers, name+" model")
		case "cycle":
			if !enabled {
				return localAction(chatui.Notice("Tools are off."))
			}
			cycle := localAction(chatui.CyclePermissions{})
			cycle.IdleOnly = true
			return cycle
		}
		if mode, ok := approvalMode(arg); ok {
			if enabled {
				local := localAction(chatui.PermissionMode(mode))
				if localDefault && mode == agent.ApprovalModeAuto {
					local.WhenIdle = &chatui.Work{BeforeStart: chatui.PermissionMode(mode), Run: func(ctx context.Context) (chatui.Result, error) {
						t.checkAllocation(ctx)
						return chatui.Result{Text: t.reviewerStatus()}, nil
					}}
				}
				return local
			}
			return chatui.Work{Run: func(context.Context) (chatui.Result, error) {
				t.setMode(arg)
				return chatui.Result{Text: t.reviewerStatus()}, nil
			}}
		}
		key, value := chatui.SplitCommand(arg)
		if arg == "default" || key == "model" && value == "default" {
			return chatui.Work{Run: func(context.Context) (chatui.Result, error) {
				t.override, t.overrideRemote = "", false
				return chatui.Result{Text: t.reviewerStatus()}, nil
			}}
		}
		if key == "model" && len(strings.Fields(value)) == 1 {
			return chatui.Work{Run: func(ctx context.Context) (chatui.Result, error) { return t.chooseReviewer(ctx, value) }}
		}
		return localAction(chatui.Notice(reviewerUsage))
	}
}

func (t *taskSession) showRoute() taskResolver {
	fields, info := t.modelFields(), t.modelInfo()
	cloud, enabled, web := t.cloud, t.enabled(), t.web && t.cloudEnabled
	remoteReviewer := t.overrideRemote

	return func(name, arg string) chatui.Invocation {
		switch arg {
		case "":
			return textResult(info + "\n\n" + showHelp)
		case "prompt":
			return work(t.commandSystem)(name, "")
		case "privacy":
			return chatui.Local{Run: func(s chatui.Snapshot) chatui.Result {
				review := s.Mode == agent.ApprovalModeAuto && s.Reviewer != "" && (remoteReviewer || modelref.HasExplicitCloudSource(s.Reviewer))
				return chatui.Result{Text: taskPrivacy(cloud, enabled, review, web)}
			}}
		}
		if result, ok := fields[arg]; ok {
			return result
		}
		return textResult(showHelp)
	}
}

func (t *taskSession) setRoute(setUsage string) taskResolver {
	return func(name, arg string) chatui.Invocation {
		key, value := chatui.SplitCommand(arg)
		var change func(*chatui.Preferences)
		var notice string
		switch key {
		case "verbose", "quiet":
			on := key == "verbose"
			change, notice = func(p *chatui.Preferences) { p.Verbose = on }, "Stats "+onOff(on)
		case "history", "nohistory":
			on := key == "history"
			change, notice = func(p *chatui.Preferences) { p.History = on }, "History "+onOff(on)
		case "wordwrap", "nowordwrap":
			on := key == "wordwrap"
			change, notice = func(p *chatui.Preferences) { p.WordWrap = on }, "Word wrap "+onOff(on)
		case "width":
			columns, err := strconv.Atoi(value)
			notice = fmt.Sprintf("Width %d", columns)
			if value == "full" {
				columns, notice = chatui.FullWidth, "Full width"
			} else if err != nil || columns < 20 {
				return localAction(chatui.Notice("Use /set width 120, or /set width full."))
			}
			change, value = func(p *chatui.Preferences) { p.Width = columns }, ""
		case "noformat", "nothink":
			if value != "" {
				return localAction(chatui.Notice("Use /set " + key + " without arguments."))
			}
			return work(t.commandSet)(name, arg)
		case "system", "parameter", "format", "think", "tools":
			return work(t.commandSet)(name, arg)
		default:
			return textResult(setUsage)
		}
		if value != "" {
			return localAction(chatui.Notice("Use /set " + key + " without arguments."))
		}
		return chatui.Local{Run: func(s chatui.Snapshot) chatui.Result {
			change(&s.Preferences)
			return chatui.Result{Action: chatui.DisplayChange{Preferences: s.Preferences, Notice: notice}}
		}}
	}
}

func onOff(on bool) string {
	if on {
		return "on"
	}
	return "off"
}

func readOrWork(read chatui.Local, handler taskHandler) taskResolver {
	run := work(handler)
	return func(name, arg string) chatui.Invocation {
		if arg == "" {
			return read
		}
		return run(name, arg)
	}
}

func withoutArgs(run taskResolver) taskResolver {
	return func(name, arg string) chatui.Invocation {
		if arg != "" {
			return localAction(chatui.Notice("Use " + name + " without arguments."))
		}
		return run(name, arg)
	}
}
