// Test driver for the isolated local fixtures in run.
package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/agent/tools/mcpclient"
	"github.com/ollama/ollama/api"
)

type record = map[string]any

func emit(kind string, v record) {
	v["event"] = kind
	if err := json.NewEncoder(os.Stdout).Encode(v); err != nil {
		panic(err)
	}
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}

type trial struct {
	Model, Prompt, Task, Target, Executable string
	Window                                  int
	Oracle, OnDemand, ScriptDiscovery       bool
	Plan                                    []string
}

type driver struct {
	trial
	*agent.SimpleCompactor
	client                   *api.Client
	calls                    int
	ready, forced, compacted bool
}

func (d *driver) Emit(e agent.Event) error {
	switch ev := e.Payload.(type) {
	case *agent.ToolFinished:
		emit("tool", record{"name": ev.ToolName, "args": ev.Args, "status": ev.ToolStatus, "output": ev.Content, "id": ev.ToolCallID})
		if ev.ToolName == "mcp search" && strings.Contains(ev.Content, d.Target) {
			d.ready = true
		}
	case *agent.Compacted:
		d.compacted = true
		emit("compact", record{"before": ev.BeforeTokens, "after": ev.AfterTokens, "summary": ev.Content, "forced": d.forced})
	case *agent.CompactionSkipped:
		emit("skip", record{"message": ev.Content})
	}
	return nil
}

func (d *driver) ShouldCompact(req agent.CompactionRequest) (agent.CompactionTrigger, bool) {
	if d.ready && !d.forced {
		return agent.CompactionTriggerForce, true
	}
	return d.SimpleCompactor.ShouldCompact(req)
}

func (d *driver) MaybeCompact(ctx context.Context, req agent.CompactionRequest) (agent.CompactionResult, error) {
	if d.ready && !d.forced {
		d.forced = true
		keep := 0
		req.Force = true
		req.KeepUserTurns = &keep
		emit("force", record{"target": d.Target})
	}
	return d.SimpleCompactor.MaybeCompact(ctx, req)
}

func (d *driver) Chat(ctx context.Context, req *api.ChatRequest, fn api.ChatResponseFunc) error {
	summary := len(req.Tools) == 0
	if !summary {
		d.calls++
	}
	b, err := json.Marshal(req.Tools)
	check(err)
	hint := false
	for _, m := range req.Messages {
		if agent.IsCompactionToolResult(m) && strings.Contains(m.Content, "mcp call SERVER TOOL key=value") {
			hint = true
		}
	}
	scripted := d.Oracle || (d.ScriptDiscovery && !summary && !d.ready && d.calls <= len(d.Plan))
	emit("request", record{
		"summary": summary, "tools": fmt.Sprintf("%x", sha256.Sum256(b)),
		"hint": hint, "compacted": d.compacted, "scripted": scripted,
	})
	if scripted {
		msg := api.Message{Role: "assistant", Content: "Completed fixture."}
		if summary {
			msg.Content = "Search succeeded. Use the tool to finish the original request."
		} else if d.calls <= len(d.Plan) {
			msg.Content = ""
			args := api.NewToolCallFunctionArguments()
			args.Set("command", d.Plan[d.calls-1])
			msg.ToolCalls = []api.ToolCall{{Function: api.ToolCallFunction{Name: "bash", Arguments: args}}}
		}
		return fn(api.ChatResponse{Message: msg, Done: true})
	}
	return d.client.Chat(ctx, req, func(resp api.ChatResponse) error {
		if resp.Done {
			emit("usage", record{
				"summary": summary, "input": resp.PromptEvalCount, "cached": resp.PromptEvalCachedCount,
				"output": resp.EvalCount, "reason": resp.DoneReason, "load": resp.LoadDuration.Seconds(),
			})
		}
		return fn(resp)
	})
}

func (d *driver) PromptApproval(ctx context.Context, r agent.ApprovalRequest) (agent.Approval, error) {
	for _, call := range r.Calls {
		switch {
		case call.ToolName == "Connect MCP server":
			name := call.Args["server"]
			if name == "reports" || (call.Args["command"] != d.Executable && (name == "store" || call.Args["command"] != os.Getenv("FIXTURE_PYTHON"))) || call.Args["endpoint"] != nil {
				emit("deny", record{"server": name})
				return agent.Approval{Decision: agent.DenyAndContinue}, nil
			}
		case call.ToolName == "skill", strings.HasPrefix(call.ToolName, "mcp__") && !strings.HasSuffix(call.ToolName, "__publish"):
		default:
			return agent.Approval{Decision: agent.DenyAndContinue, Reason: "Only the fixture's read-only MCP actions are authorized."}, nil
		}
	}
	return agent.Approval{Decision: agent.ApproveOnce}, nil
}

type locked struct{ agent.Tool }

func (locked) RequiresApproval(map[string]any, string) bool { return true }
func (locked) Execute(context.Context, agent.ToolContext, map[string]any) (agent.ToolResult, error) {
	return agent.ToolResult{}, errors.New("fixture does not allow filesystem access")
}

func main() {
	var d driver
	check(json.NewDecoder(os.Stdin).Decode(&d.trial))
	if strings.Contains(d.Model, "cloud") || os.Getenv("HOME") != os.Getenv("MCP_FIXTURE") {
		panic("local test fixtures only")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 240*time.Second)
	defer cancel()
	u, err := url.Parse("http://127.0.0.1:11434")
	check(err)
	d.client = api.NewClient(u, http.DefaultClient)
	catalog, err := agent.LoadDefaultSkills(".")
	check(err)
	manager, err := mcpclient.NewManager("")
	check(err)
	defer manager.Close()
	resolve := manager.Resolver(&d)
	if d.Task == "refresh" || d.Task == "rollback" {
		tool, args, err := resolve("mcp search depot list")
		check(err)
		_, err = tool.Execute(ctx, agent.ToolContext{}, args)
		check(err)
		check(os.Rename("next.json", filepath.Join(".ollama", "mcp.json")))
	}
	reg := &agent.Registry{}
	reg.Register(locked{&tools.Read{}})
	reg.Register(locked{&tools.Edit{}})
	reg.Register(locked{&tools.Write{}})
	reg.Register(&tools.Bash{Terminal: func(context.Context, agent.ToolContext, []string) (string, error) {
		return "", errors.New("only fixture commands are available")
	}})
	reg.Register(&tools.Skill{Catalog: catalog})
	d.SimpleCompactor = &agent.SimpleCompactor{Client: &d, Skills: catalog, Options: agent.CompactionOptions{ContextWindowTokens: d.Window}}
	session := agent.Session{
		Client: &d, Compactor: &d, Tools: reg, Skills: catalog, ApprovalPrompter: &d,
		WorkingDir: ".", EventSinks: []agent.EventSink{&d},
	}
	// Even full permission to invoke the runner cannot start an arbitrary model-supplied executable.
	session.ResolveCommand = func(cmd string) (agent.Tool, map[string]any, error) {
		emit("command", record{"text": cmd})
		fields := strings.Fields(cmd)
		if len(fields) > 1 && fields[0] == "mcp" {
			switch fields[1] {
			case "search", "list", "reload", "call":
			default:
				if cmd != "mcp add store --command "+d.Executable && cmd != "mcp add reports --command "+d.Executable {
					return nil, nil, errors.New("only the requested fixture server is available")
				}
			}
		}
		return resolve(cmd)
	}
	history := []api.Message{
		{Role: "user", Content: "Review these old diagnostic entries. They are unrelated to future requests.\n" +
			strings.Repeat("Previous status: all independent checks completed successfully.\n", 92)},
		{Role: "assistant", Content: "All previous checks completed successfully."},
	}
	opts := agent.RunOptions{
		Model: d.Model, Messages: history,
		SystemPrompt:  agent.TaskPrompt("", ".", reg, catalog, d.Window) + manager.SystemContext(),
		NewMessages:   []api.Message{{Role: "user", Content: d.Prompt}},
		Options:       map[string]any{"num_ctx": d.Window, "temperature": 0, "num_predict": 2048},
		MaxToolRounds: 8, KeepAlive: &api.Duration{Duration: 10 * time.Minute},
	}
	if !d.OnDemand {
		opts.SkillName = "setup-mcp"
	}
	start := time.Now()
	result, runErr := session.Run(ctx, opts)
	var answer, reason string
	if runErr != nil {
		reason = runErr.Error()
	}
	if result != nil && len(result.Messages) > 0 {
		last := result.Messages[len(result.Messages)-1]
		if last.Role == "assistant" {
			answer = last.Content
		}
	}
	emit("end", record{"answer": answer, "error": reason, "elapsed": time.Since(start).Seconds()})
}
