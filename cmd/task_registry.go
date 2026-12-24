package cmd

import (
	"context"
	"strings"

	"github.com/ollama/ollama/agent"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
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

func picker(open func(string) (chatui.Picker, error), invocation string) chatui.Work {
	return chatui.Work{Picker: true, Run: func(context.Context) (chatui.Result, error) {
		result, err := open(invocation)
		return chatui.Result{Action: result}, err
	}}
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
	efforts := t.thinkingArguments()
	setUsage := t.setUsage()
	model := func(name, arg string) chatui.Invocation {
		if arg == "" {
			return picker(t.modelPicker, name)
		}
		return work(t.commandModel)(name, arg)
	}
	commands := chatui.Catalog{
		{Name: "/help", Aliases: []string{"/?"}, Description: "Show commands", Resolve: helpRoute(setUsage)},
		{Name: "/model", Description: "Switch models and keep the conversation", Resolve: model},
		{
			Name: "/reviewer", Description: "Set permissions or choose a reviewer", Arguments: []string{"model", "ask", "auto", "full", "default"},
			Resolve: t.reviewerRoute(),
		},
		{Name: "/clear", Aliases: []string{"/new"}, Description: "Clear this conversation", Resolve: withoutArgs(work(t.commandClear))},
		{Name: "/compact", Description: "Summarize older messages", Resolve: withoutArgs(work(t.commandCompact))},
		{Name: "/think", Description: "Show thinking or set model effort", Arguments: efforts, Resolve: func(name, arg string) chatui.Invocation {
			return chatui.ThinkingSettings(name, arg, efforts)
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
			"history", "nohistory", "wordwrap", "nowordwrap", "think", "nothink", "tools on", "tools off",
		}, Resolve: t.setRoute(setUsage)},
		{Name: "/skills", Description: "List or import skills", Arguments: []string{"import codex", "import claude"}, Resolve: readOrWork(t.skillList(), t.commandSkills)},
		{Name: "/web", Description: "Manage web tools", Arguments: []string{"on", "off"}, Resolve: readOrWork(textResult(webStatus(t.web)), t.commandWeb)},
		{Name: "/hotkeys", Description: "Show keyboard shortcuts", Resolve: func(_, _ string) chatui.Invocation { return textResult(hotkeys) }},
		{Name: "/bye", Aliases: []string{"/exit", "/quit"}, Description: "Exit Ollama", Resolve: withoutArgs(func(_, _ string) chatui.Invocation {
			return chatui.Local{IdleOnly: true, Run: func(chatui.Snapshot) chatui.Result { return chatui.Result{Action: chatui.Exit{}} }}
		})},
	}
	if t.mcpManager != nil {
		commands = append(commands, chatui.Command{Name: "/mcp", Description: "Manage MCP servers", Arguments: []string{"add", "list", "reload", "enable", "disable", "remove", "reconnect"}, Resolve: t.mcpRoute})
	} else if t.mcp != nil {
		list := textResult(t.mcpList())
		commands = append(commands, chatui.Command{Name: "/mcp", Description: "List MCP tools", Resolve: withoutArgs(func(_, _ string) chatui.Invocation { return list })})
	}
	return commands
}

func inspectRequest(handler taskHandler) taskResolver {
	return func(name, arg string) chatui.Invocation {
		idle := chatui.Work{Run: func(ctx context.Context) (chatui.Result, error) {
			return handler(ctx, name, arg)
		}}
		if arg != "" {
			return idle
		}
		return chatui.Local{WhenIdle: &idle, Run: func(s chatui.Snapshot) chatui.Result {
			if s.Request == nil {
				return chatui.Result{Action: chatui.Notice("No active model request")}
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
		text += " · reviewer " + reviewer
	} else if effective == agent.ApprovalModeReview && mode == agent.ApprovalModeAuto {
		text += " · Auto resumes when a reviewer is available"
	}
	if usage {
		text += "\n" + reviewerUsage
	}
	return text
}

func (t *taskSession) reviewerStatus() string {
	r := t.reviewer()
	return reviewerStatus(t.approvals.Mode(), t.approvals.EffectiveMode(r != ""), r, false)
}

func helpRoute(setUsage string) taskResolver {
	return func(_, arg string) chatui.Invocation {
		switch strings.TrimPrefix(arg, "/") {
		case "set":
			return textResult(setUsage)
		case "show":
			return textResult(showHelp)
		case "shortcuts", "shortcut":
			return textResult(hotkeys)
		}
		return chatui.Local{Run: func(s chatui.Snapshot) chatui.Result { return chatui.Result{Text: s.Help} }}
	}
}

func (t *taskSession) reviewerRoute() taskResolver {
	enabled := t.enabled()
	localDefault := enabled && !t.cloud && t.override == ""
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
			return picker(t.reviewerPicker, name+" model")
		case "cycle":
			if !enabled {
				return localAction(chatui.Notice("tools are off"))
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
	fields := t.modelFields()
	cloud, enabled, web := t.cloud, t.enabled(), t.web && t.cloudEnabled
	remoteReviewer, mcp := t.overrideRemote, t.hasMCP()

	return func(name, arg string) chatui.Invocation {
		switch arg {
		case "prompt":
			return work(t.commandSystem)(name, "")
		case "privacy":
			return chatui.Local{Run: func(s chatui.Snapshot) chatui.Result {
				review := s.Mode == agent.ApprovalModeAuto && s.Reviewer != "" && (remoteReviewer || modelref.HasExplicitCloudSource(s.Reviewer))
				return chatui.Result{Text: taskPrivacy(cloud, enabled, review, web, mcp)}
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
		switch key {
		case "verbose", "quiet":
			change = func(p *chatui.Preferences) { p.Verbose = key == "verbose" }
		case "history", "nohistory":
			change = func(p *chatui.Preferences) { p.History = key == "history" }
		case "wordwrap", "nowordwrap":
			change = func(p *chatui.Preferences) { p.WordWrap = key == "wordwrap" }
		case "noformat", "nothink":
			if value != "" {
				return localAction(chatui.Notice("use /set " + key + " without arguments"))
			}
			return work(t.commandSet)(name, arg)
		case "system", "parameter", "format", "think", "tools":
			return work(t.commandSet)(name, arg)
		default:
			return textResult(setUsage)
		}
		if value != "" {
			return localAction(chatui.Notice("use /set " + key + " without arguments"))
		}
		return chatui.Local{Run: func(s chatui.Snapshot) chatui.Result {
			change(&s.Preferences)
			return chatui.Result{Action: chatui.DisplayChange{Preferences: s.Preferences, Notice: "Updated " + key}}
		}}
	}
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
			return localAction(chatui.Notice("use " + name + " without arguments"))
		}
		return run(name, arg)
	}
}
