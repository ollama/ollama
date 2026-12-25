package cmd

import (
	"context"
	"fmt"
	"strings"

	"github.com/google/uuid"
	"github.com/ollama/ollama/agent"
)

func (a *acpServer) commands(s *acpSession) {
	commands := []acpObject{
		{"name": "clear", "description": "Clear the current conversation context"},
		{"name": "compact", "description": "Summarize older messages"},
		{"name": "system", "description": "Show the active system prompt"},
	}
	if s.task.mcp != nil {
		commands = append(commands, acpObject{"name": "mcp", "description": "List MCP tools"})
	}
	if s.task.enabled() {
		commands = append(commands, acpObject{"name": "skills", "description": "List available skills"})
		for _, skill := range s.task.skills.List() {
			commands = append(commands, acpObject{"name": skill.Name, "description": skillDescription(skill.Description), "input": acpObject{"hint": "Task for this skill"}})
		}
	}
	a.send(acpObject{"method": "session/update", "params": acpObject{
		"sessionId": s.id,
		"update":    acpObject{"sessionUpdate": "available_commands_update", "availableCommands": commands},
	}})
}

func (t *acpTurn) message(text string) error {
	return t.update(acpObject{"sessionUpdate": "agent_message_chunk", "content": acpText(text)})
}

func (t *acpTurn) usage(used int) error {
	if size := t.session.task.window; size > 0 {
		return t.update(acpObject{"sessionUpdate": "usage_update", "used": used, "size": size})
	}
	return nil
}

func (t *acpTurn) compacted(summary string, used int) error {
	if t.server.caps.Session.Compaction != nil {
		update := acpObject{"sessionUpdate": "compaction_update", "compactionId": uuid.NewString(), "status": "completed"}
		if summary != "" {
			update["summary"] = []acpObject{acpText(summary)}
		}
		if err := t.update(update); err != nil {
			return err
		}
	}
	return t.usage(used)
}

func (t *acpTurn) command(ctx context.Context, text string, core *agent.Session, opts agent.RunOptions) (bool, error) {
	task := &t.session.task
	fields := strings.Fields(text)
	cmd := fields[0]
	if cmd == "/mcp" && task.mcp == nil {
		return false, nil
	}
	switch cmd {
	case "/clear", "/compact", "/system", "/skills", "/mcp":
		if len(fields) > 1 {
			return true, t.message("Use " + cmd + " without arguments.")
		}
	default:
		return false, nil
	}
	switch cmd {
	case "/mcp":
		return true, t.message(task.mcpList())
	case "/clear":
		_, _ = task.commandClear(ctx, cmd, "")
		if err := t.usage(0); err != nil {
			return true, err
		}
		return true, t.message("Conversation context cleared.")
	case "/system":
		if opts.SystemPrompt == "" {
			return true, t.message("No system prompt.")
		}
		return true, t.message(opts.SystemPrompt)
	case "/compact":
		result, err := task.conversation.compact(ctx, core, opts)
		if err != nil {
			return true, t.message("Could not compact context. " + err.Error())
		}
		if !result.Compacted {
			return true, t.message(agent.CompactionSkippedMessage(result.Reason))
		}
		if err := t.compacted(result.Summary, result.AfterTokens); err != nil {
			return true, err
		}
		if t.server.caps.Session.Compaction == nil {
			return true, t.message(fmt.Sprintf("Context compacted from %d to %d tokens.\n\n%s", result.BeforeTokens, result.AfterTokens, result.Summary))
		}
		return true, nil
	case "/skills":
		if !task.enabled() || len(task.skills.List()) == 0 {
			return true, t.message("No skills available.")
		}
		var lines []string
		for _, sk := range task.skills.List() {
			lines = append(lines, "/"+sk.Name+"  "+skillDescription(sk.Description))
		}
		return true, t.message(strings.Join(lines, "\n"))
	}
	return false, nil
}
