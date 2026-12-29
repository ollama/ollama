package cmd

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/google/uuid"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/agentstore"
	"github.com/ollama/ollama/types/model"
)

func (p acpSetup) directory() (string, bool, error) {
	dir, err := filepath.EvalSymlinks(p.Cwd)
	if err != nil {
		return "", false, errors.New("working directory does not exist")
	}
	if st, err := os.Stat(dir); err != nil || !st.IsDir() || filepath.Dir(dir) == dir {
		return "", false, errors.New("choose a project directory")
	}
	// Some editors open a session in $HOME just to discover available models.
	if inHome(dir) && p.SessionID == "" && len(p.MCPServers) == 0 && p.ConfigOptions == nil {
		return dir, true, nil
	}
	if containsHome, err := tools.ContainsHome(dir); err != nil || containsHome {
		return "", false, errors.New("choose a project folder that does not contain your home directory")
	}
	return dir, false, nil
}

func (a *acpServer) openSession(ctx context.Context, id json.RawMessage, p acpSetup, preview bool) {
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	settings, err := p.settings()
	if err != nil {
		a.fail(id, -32602, err.Error())
		return
	}
	dir, discovery, err := p.directory()
	if err != nil {
		a.fail(id, -32602, err.Error())
		return
	}
	s := &acpSession{id: p.SessionID, task: taskSession{dir: dir, client: a.client}, discoveryOnly: discovery}
	modelName := a.model
	var saved agentstore.State
	if p.SessionID != "" {
		a.mu.Lock()
		active := a.sessions[s.id] != nil
		a.mu.Unlock()
		if active {
			a.fail(id, -32600, "Session already open")
			return
		}
		saved, s.revision, err = a.store.Load(ctx, s.id, dir)
		if errors.Is(err, sql.ErrNoRows) {
			a.unknownSession(id, s.id)
			return
		}
		if err != nil {
			a.fail(id, -32603, "Cannot restore session: "+err.Error())
			return
		}
		modelName = saved.Model
		s.task.conversation.prompt = saved.Messages
	}
	info, err := a.client.Show(ctx, &api.ShowRequest{Model: modelName})
	if err != nil {
		a.fail(id, -32603, "Cannot open model: "+err.Error())
		return
	}
	if !slices.Contains(info.Capabilities, model.CapabilityCompletion) {
		a.fail(id, -32602, "ACP requires a chat model")
		return
	}
	// The server already prepends the model's stored messages.
	s.task.configureModel(modelName, info, false)
	if p.SessionID != "" {
		if s.task.cloud != saved.Cloud {
			a.fail(id, -32602, "The saved model has changed between local and cloud")
			return
		}
		if hasChoice(s.task.efforts(), saved.Effort) {
			_ = s.task.setThinkingEffort(saved.Effort)
		}
	}
	if err := s.configure(ctx, a, settings); err != nil {
		a.fail(id, -32602, err.Error())
		return
	}
	result := acpObject{"configOptions": s.options()}
	if preview {
		a.reply(id, result)
		return
	}
	if !discovery {
		if err := s.connect(ctx, p.MCPServers); err != nil {
			s.close()
			a.fail(id, -32602, err.Error())
			return
		}
		if s.task.enabled() {
			result["modes"] = s.modes()
		}
	}
	if p.SessionID == "" {
		s.id = uuid.NewString()
		if err := a.saveSession(ctx, s); err != nil {
			s.close()
			a.fail(id, -32603, err.Error())
			return
		}
		result["sessionId"] = s.id
	}
	a.mu.Lock()
	if a.sessions[s.id] != nil {
		a.mu.Unlock()
		s.close()
		a.fail(id, -32600, "Session already open")
		return
	}
	a.sessions[s.id] = s
	a.reply(id, result)
	if !discovery {
		a.commands(s)
	}
	a.mu.Unlock()
}

func (s *acpSession) connect(ctx context.Context, servers []acpMCPServer) error {
	if err := s.mcp.connect(ctx, s.task.dir, servers); err != nil {
		return err
	}
	if err := s.task.loadSkills(ctx, nil); err != nil {
		return err
	}
	// CLI setup skills are for configuring the editor, not for an active ACP session.
	for _, skill := range s.task.skills.List() {
		if skill.Path == "" {
			s.task.skills.ExcludeNames([]string{skill.Name})
		}
	}
	return nil
}

func (a *acpServer) saveSession(ctx context.Context, s *acpSession) error {
	if a.store == nil || s.discoveryOnly {
		return nil
	}
	task := &s.task
	state := agentstore.State{Model: task.opts.Model, Cloud: task.cloud, Messages: task.conversation.prompt}
	if task.opts.Think != nil {
		state.Effort = fmt.Sprint(task.opts.Think.Value)
	}
	if a.hideThinking {
		state.Messages = slices.Clone(state.Messages)
		for i := range state.Messages {
			state.Messages[i].Thinking = ""
		}
	}
	if err := a.store.Save(ctx, s.id, task.dir, s.revision, state); err != nil {
		return fmt.Errorf("could not save session: %w", err)
	}
	s.revision++
	return nil
}

func (a *acpServer) closeSession(ctx context.Context, id json.RawMessage, sessionID string, remove bool) error {
	if remove && a.store == nil {
		return a.fail(id, -32603, "Session history unavailable")
	}
	a.mu.Lock()
	s := a.sessions[sessionID]
	delete(a.sessions, sessionID)
	var turn *acpTurn
	if s != nil {
		turn = s.active
	}
	a.mu.Unlock()
	if turn != nil {
		turn.cancel()
	}
	a.workers.Go(func() {
		if turn != nil {
			<-turn.done
		}
		if s != nil {
			s.close()
		}
		if remove {
			if err := a.store.Delete(ctx, sessionID); err != nil {
				a.fail(id, -32603, "Cannot delete session: "+err.Error())
				return
			}
		}
		a.reply(id, acpObject{})
	})
	return nil
}

func (a *acpServer) unknownSession(id json.RawMessage, sessionID string) error {
	return a.send(acpObject{"id": id, "error": acpObject{
		"code": -32002, "message": "Session not found", "data": acpObject{"sessionId": sessionID},
	}})
}
