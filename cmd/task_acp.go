package cmd

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/agentstore"
	"github.com/ollama/ollama/version"
)

func acpEnabled(cmd *cobra.Command) bool {
	enabled, _ := cmd.Flags().GetBool("acp")
	return enabled && experimentalChat(cmd)
}

func validateACP(cmd *cobra.Command, args []string) error {
	if len(args) != 1 || strings.TrimSpace(args[0]) == "" {
		return errors.New("--acp requires a model and reads prompts from its client")
	}
	var err error
	cmd.Flags().Visit(func(flag *pflag.Flag) {
		switch flag.Name {
		case experimentalChatFlag, "acp", "hidethinking", "permission-mode", "auto", "yolo", "review-model":
		default:
			err = fmt.Errorf("--%s cannot be used with --acp", flag.Name)
		}
	})
	if _, ok := approvalMode(runPermissionMode(cmd, true)); !ok {
		return errors.New("--acp expects --permission-mode ask, auto or full")
	}
	return err
}

func runACP(cmd *cobra.Command, name string) error {
	client, err := api.ClientFromEnvironment()
	if err != nil {
		return err
	}
	hide, _ := cmd.Flags().GetBool("hidethinking")
	reviewer, _ := cmd.Flags().GetString("review-model")
	var store *agentstore.Store
	if !envconfig.NoHistory() {
		store, err = agentstore.Open()
		if err != nil {
			fmt.Fprintln(cmd.ErrOrStderr(), "ACP session history unavailable:", err)
		} else {
			defer store.Close()
		}
	}
	a := &acpServer{
		store:  store,
		client: client, model: name, hideThinking: hide,
		mode: runPermissionMode(cmd, true), reviewer: reviewer,
		out:      json.NewEncoder(cmd.OutOrStdout()),
		sessions: make(map[string]*acpSession),
		pending:  make(map[string]acpPending),
	}
	return a.serve(cmd.Context(), cmd.InOrStdin())
}

type acpObject map[string]any

type acpMessage struct {
	Version string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params"`
	Result  json.RawMessage `json:"result"`
	Error   json.RawMessage `json:"error"`
}

type acpPending struct {
	reply chan acpMessage
	// A cancelled create can still return a live terminal. Keep only its session
	// ID until the client replies, without holding the turn or a waiting worker.
	cancelledTerminalSession string
}

type acpClientCapabilities struct {
	FS       struct{ ReadTextFile, WriteTextFile bool }
	Terminal bool
	Session  struct{ Compaction *struct{} }
}

type acpServer struct {
	store        *agentstore.Store
	client       *api.Client
	model        string
	mode         string
	reviewer     string
	hideThinking bool
	initialized  bool
	caps         acpClientCapabilities
	closed       <-chan struct{}

	outMu    sync.Mutex
	out      *json.Encoder
	workers  sync.WaitGroup
	mu       sync.Mutex
	sessions map[string]*acpSession
	pending  map[string]acpPending
}

type acpSession struct {
	revision      int64
	discoveryOnly bool
	id            string
	task          taskSession
	mcp           acpMCP
	active        *acpTurn
	models        []acpChoice
	configuring   bool
}

type acpTurn struct {
	server     *acpServer
	session    *acpSession
	requestID  json.RawMessage
	cancel     context.CancelFunc
	done       chan struct{}
	calls      map[string]*acpCall
	used       int
	allocation <-chan int
	editor     tools.Editor
}

type acpCall struct {
	id         string
	review     *agent.ReviewDecision
	change     *tools.TextChange
	terminal   string
	output     string
	lastOutput time.Time
}

func (s *acpSession) close() {
	s.mcp.close()
	s.task.outputs.Close()
}

func (a *acpServer) send(msg acpObject) error {
	msg["jsonrpc"] = "2.0"
	a.outMu.Lock()
	defer a.outMu.Unlock()
	return a.out.Encode(msg)
}

func (a *acpServer) reply(id json.RawMessage, result any) error {
	return a.send(acpObject{"id": id, "result": result})
}

func (a *acpServer) fail(id json.RawMessage, code int, message string) error {
	return a.send(acpObject{"id": id, "error": acpObject{"code": code, "message": message}})
}

func (a *acpServer) serve(ctx context.Context, in io.Reader) error {
	ctx, cancel := context.WithCancel(ctx)
	a.closed = ctx.Done()
	defer func() {
		cancel()
		a.workers.Wait()
		for _, s := range a.sessions {
			s.close()
		}
	}()
	scanner := bufio.NewScanner(in)
	scanner.Buffer(nil, 16<<20)
	for scanner.Scan() {
		var msg acpMessage
		if err := json.Unmarshal(scanner.Bytes(), &msg); err != nil {
			code, message := -32700, "Parse error"
			if json.Valid(scanner.Bytes()) {
				code, message = -32600, "Invalid request"
			}
			if err := a.fail(nil, code, message); err != nil {
				return err
			}
			continue
		}
		if err := a.dispatch(ctx, msg); err != nil {
			return err
		}
	}
	return scanner.Err()
}

// Read requests in wire order. Model calls and MCP startup must never block a
// cancellation or permission reply arriving on the same pipe.
func (a *acpServer) dispatch(ctx context.Context, msg acpMessage) error {
	if len(msg.ID) > 0 && !strings.ContainsRune(`"0123456789-`, rune(msg.ID[0])) {
		return a.fail(nil, -32600, "Expected a number or string id")
	}
	if msg.Version != "2.0" {
		return a.fail(msg.ID, -32600, "Invalid request")
	}
	if msg.Method == "" {
		if msg.Result == nil && msg.Error == nil {
			return a.fail(msg.ID, -32600, "Invalid request")
		}
		a.resolveRequest(msg)
		return nil
	}
	if msg.ID == nil {
		if msg.Method == "session/cancel" || msg.Method == "$/cancel_request" {
			a.cancel(msg)
		}
		return nil
	}
	if !a.initialized && msg.Method != "initialize" {
		return a.fail(msg.ID, -32600, "Initialize the connection first")
	}
	switch msg.Method {
	case "initialize":
		var p struct {
			ProtocolVersion    int
			ClientCapabilities acpClientCapabilities
		}
		if a.initialized || json.Unmarshal(msg.Params, &p) != nil || p.ProtocolVersion < 1 {
			return a.fail(msg.ID, -32602, "Expected one initialize request with protocolVersion")
		}
		a.initialized = true
		a.caps = p.ClientCapabilities
		capabilities := acpObject{"close": acpObject{}, "options": acpObject{}}
		if a.store != nil {
			capabilities["resume"] = acpObject{}
			capabilities["delete"] = acpObject{}
		}
		return a.reply(msg.ID, acpObject{
			"protocolVersion": 1, "authMethods": []any{},
			"agentInfo":         acpObject{"name": "ollama", "version": version.Version},
			"agentCapabilities": acpObject{"sessionCapabilities": capabilities},
		})
	case "session/new", "session/options", "session/resume":
		var p acpSetup
		if json.Unmarshal(msg.Params, &p) != nil || !filepath.IsAbs(p.Cwd) || len(p.AdditionalDirectories) > 0 || p.SystemPrompt != nil {
			return a.fail(msg.ID, -32602, "Expected one absolute working directory and optional stdio MCP servers")
		}
		if msg.Method == "session/resume" {
			if p.SessionID == "" {
				return a.fail(msg.ID, -32602, "Expected a sessionId")
			}
			if a.store == nil {
				return a.fail(msg.ID, -32603, "Session history unavailable")
			}
		} else if p.SessionID != "" {
			return a.unknownSession(msg.ID, p.SessionID)
		}
		a.workers.Go(func() { a.openSession(ctx, msg.ID, p, msg.Method == "session/options") })
		return nil
	case "session/set_config_option", "session/set_mode":
		return a.setOption(ctx, msg)
	case "session/prompt", "session/close", "session/delete":
		var p struct {
			SessionID string
			Prompt    []acpBlock
		}
		if json.Unmarshal(msg.Params, &p) != nil || p.SessionID == "" {
			return a.fail(msg.ID, -32602, "Expected sessionId")
		}
		if msg.Method != "session/prompt" {
			return a.closeSession(ctx, msg.ID, p.SessionID, msg.Method == "session/delete")
		}
		return a.prompt(ctx, msg.ID, p.SessionID, p.Prompt)
	default:
		return a.fail(msg.ID, -32601, "Method not found")
	}
}

func (a *acpServer) cancel(msg acpMessage) {
	var p struct {
		SessionID string
		RequestID json.RawMessage
	}
	if json.Unmarshal(msg.Params, &p) != nil {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if msg.Method == "session/cancel" {
		if s := a.sessions[p.SessionID]; s != nil && s.active != nil {
			s.active.cancel()
		}
		return
	}
	for _, s := range a.sessions {
		if t := s.active; t != nil && bytes.Equal(t.requestID, p.RequestID) {
			t.cancel()
		}
	}
}

func (a *acpServer) prompt(ctx context.Context, id json.RawMessage, sessionID string, blocks []acpBlock) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	s := a.sessions[sessionID]
	if s == nil {
		return a.unknownSession(id, sessionID)
	}
	if s.discoveryOnly {
		return a.fail(id, -32602, "Open a project folder before sending a prompt")
	}
	if s.configuring {
		return a.fail(id, -32600, "Wait for the configuration change to finish")
	}
	if s.active != nil {
		return a.fail(id, -32600, "Session already has a running prompt")
	}
	text, err := acpPrompt(blocks)
	if err != nil {
		return a.fail(id, -32602, err.Error())
	}
	ctx, cancel := context.WithCancel(ctx)
	t := &acpTurn{server: a, session: s, requestID: id, cancel: cancel, done: make(chan struct{}), calls: make(map[string]*acpCall)}
	s.active = t
	a.workers.Go(func() {
		defer close(t.done)
		defer cancel()
		reason, err := t.run(ctx, text)
		a.mu.Lock()
		defer a.mu.Unlock()
		s.active = nil
		if err != nil {
			a.fail(id, -32603, err.Error())
			return
		}
		a.reply(id, acpObject{"stopReason": reason})
	})
	return nil
}

func (t *acpTurn) request(ctx context.Context, method string, params acpObject, result any) error {
	return t.server.request(ctx, t.session.id, method, params, result)
}

func (a *acpServer) request(ctx context.Context, sessionID, method string, params acpObject, result any) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	id := uuid.NewString()
	reply := make(chan acpMessage, 1)
	a.mu.Lock()
	a.pending[id] = acpPending{reply: reply}
	a.mu.Unlock()
	params["sessionId"] = sessionID
	if err := a.send(acpObject{"id": id, "method": method, "params": params}); err != nil {
		a.mu.Lock()
		delete(a.pending, id)
		a.mu.Unlock()
		return err
	}
	var msg acpMessage
	select {
	case <-ctx.Done():
		a.mu.Lock()
		_, pending := a.pending[id]
		if method == "terminal/create" && pending {
			a.pending[id] = acpPending{cancelledTerminalSession: sessionID}
		} else {
			delete(a.pending, id)
		}
		a.mu.Unlock()
		if method != "terminal/create" {
			return ctx.Err()
		}
		if pending {
			a.send(acpObject{"method": "$/cancel_request", "params": acpObject{"requestId": id}})
			return ctx.Err()
		}
		// The reply won the race. The caller still needs the ID for cleanup.
		msg = <-reply
	case <-a.closed:
		return context.Canceled
	case msg = <-reply:
	}
	if err := ctx.Err(); err != nil && method != "terminal/create" {
		return err
	}
	if msg.Error != nil {
		var e struct{ Message string }
		if json.Unmarshal(msg.Error, &e) == nil && e.Message != "" {
			return fmt.Errorf("%s: %s", method, e.Message)
		}
		return fmt.Errorf("%s failed", method)
	}
	if len(msg.Result) == 0 || msg.Result[0] != '{' || json.Unmarshal(msg.Result, result) != nil {
		return fmt.Errorf("invalid %s response", method)
	}
	return nil
}

func (a *acpServer) resolveRequest(msg acpMessage) {
	var id string
	if json.Unmarshal(msg.ID, &id) != nil {
		return
	}
	a.mu.Lock()
	p := a.pending[id]
	delete(a.pending, id)
	a.mu.Unlock()
	if p.reply != nil {
		p.reply <- msg
	} else if p.cancelledTerminalSession != "" && msg.Error == nil {
		var created struct{ TerminalID string }
		if json.Unmarshal(msg.Result, &created) == nil && created.TerminalID != "" {
			a.workers.Go(func() { a.releaseTerminal(p.cancelledTerminalSession, created.TerminalID, false) })
		}
	}
}
