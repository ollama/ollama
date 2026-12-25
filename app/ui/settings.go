//go:build windows || darwin

package ui

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
	"github.com/ollama/ollama/app/server"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/modelref"
)

// Prefs are what new messages run with: the model and how hard it thinks,
// whether it searches the web, whether it can work with files and commands
// (agent mode), when those ask (ask or auto), and how the window looks. They're
// kept where the Ollama app kept the model, thinking level, web search and agent
// mode; the rest are kept with the app's chat settings.
type Prefs struct {
	Model     string `json:"model"`
	Effort    string `json:"effort"`
	Mode      string `json:"mode"`
	WebSearch bool   `json:"webSearch"`
	Agent     bool   `json:"agent"`
	// Appearance is light or dark, or empty for the computer's own.
	Appearance string `json:"appearance"`
}

// auto says whether Auto works with a model. What one in the cloud does is
// reviewed there. What one on this computer does stays on it, so the model
// reviews its own, which takes a context length of
// agent.LocalReviewerMinContext. Without that, Auto asks as Ask does.
func (s *Server) auto(ctx context.Context, model string) bool {
	name := agent.ModelID(model)
	if catalog.IsCloud(model) || modelref.HasExplicitCloudSource(name) {
		return true
	}
	show, err := s.Client.Show(ctx, &api.ShowRequest{Model: name})
	if err != nil {
		return false
	}
	window, allocated := s.chats.window(ctx, show, name, false)
	if allocated == 0 {
		// It isn't loaded, so this is what it will be loaded with.
		o, err := s.ollama(ctx)
		if err != nil {
			return false
		}
		allocated = min(window, cmp.Or(o.ContextLength, o.DefaultContextLength))
	}
	return allocated >= agent.LocalReviewerMinContext
}

// prefs reads the saved prefs, with defaults for anything missing. With no
// model saved, it suggests one this computer runs well.
func (s *Server) prefs(ctx context.Context) Prefs {
	p := s.saved()
	// With cloud off, a cloud model can't run, so chats use one here until
	// it's back on.
	if catalog.IsCloud(p.Model) {
		if disabled, _, err := s.Store.CloudStatus(); err == nil && disabled {
			p.Model = cmp.Or(s.here(ctx), p.Model)
		}
	}
	if p.Model == "" {
		p.Model = "gemma4:12b"
		ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
		defer cancel()
		if c, err := catalog.Load(ctx, s.Client); err == nil {
			if m, ok := c.Suggested(); ok {
				p.Model = m.Name
			}
		}
	}
	return p
}

// here is a model on this computer to use instead of one in the cloud: a
// recommended one that's here, or else any that's here, or else the first
// recommended one to download.
func (s *Server) here(ctx context.Context) string {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	c, err := catalog.Load(ctx, s.Client)
	if err != nil {
		return ""
	}
	for _, list := range [][]catalog.Model{c.Recommended, c.All()} {
		for _, m := range list {
			if !m.Cloud && m.Installed {
				return m.Name
			}
		}
	}
	for _, m := range c.Recommended {
		if !m.Cloud {
			return m.Name
		}
	}
	return ""
}

// saved reads the saved prefs, leaving the model empty if none is saved.
func (s *Server) saved() Prefs {
	settings, _ := s.Store.Settings()
	p := Prefs{Model: settings.SelectedModel, Effort: settings.ThinkLevel, Mode: "ask", WebSearch: settings.WebSearchEnabled, Agent: settings.Agent}
	if data, err := s.Store.ChatSettings(); err == nil && len(data) > 0 {
		var saved struct {
			Mode       string `json:"mode"`
			Appearance string `json:"appearance"`
		}
		if json.Unmarshal(data, &saved) == nil {
			if saved.Mode == "ask" || saved.Mode == "auto" {
				p.Mode = saved.Mode
			}
			if saved.Appearance == "light" || saved.Appearance == "dark" {
				p.Appearance = saved.Appearance
			}
		}
	}
	return p
}

// ownFolder is where a chat works unless the person chooses another folder for
// it: one of Ollama's own, rather than everything in their home folder. A chat
// makes it when it first needs it.
func ownFolder() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, "Ollama")
}

func isFolder(path string) bool {
	info, err := os.Stat(path)
	return path != "" && err == nil && info.IsDir()
}

// setPrefs saves the prefs and has the chats use them.
func (s *Server) setPrefs(p Prefs) error {
	if p.Model == "" {
		return errors.New("choose a model")
	}
	if p.Mode != "ask" && p.Mode != "auto" {
		return errors.New("choose Ask or Auto")
	}
	if p.Appearance != "" && p.Appearance != "light" && p.Appearance != "dark" {
		return errors.New("choose light or dark")
	}
	old := s.saved()
	settings, err := s.Store.Settings()
	if err != nil {
		return err
	}
	settings.SelectedModel, settings.ThinkLevel = p.Model, p.Effort
	settings.WebSearchEnabled, settings.Agent = p.WebSearch, p.Agent
	if err := s.Store.SetSettings(settings); err != nil {
		return err
	}
	// The chat settings may hold other apps' settings too, so only these
	// change.
	saved := map[string]any{}
	if data, err := s.Store.ChatSettings(); err == nil && len(data) > 0 {
		json.Unmarshal(data, &saved)
	}
	saved["mode"], saved["appearance"] = p.Mode, p.Appearance
	data, err := json.Marshal(saved)
	if err != nil {
		return err
	}
	if err := s.Store.SetChatSettings(data); err != nil {
		return err
	}
	s.chats.setMode(p.Mode)
	if p.Appearance != old.Appearance && s.Host.Appearance != nil {
		s.Host.Appearance(p.Appearance)
	}
	return nil
}

// Ollama is how Ollama itself runs, as Settings shows it.
type Ollama struct {
	// Cloud turns on cloud models and web search. CloudLocked says
	// OLLAMA_NO_CLOUD keeps it off.
	Cloud       bool `json:"cloud"`
	CloudLocked bool `json:"cloudLocked,omitempty"`
	// Expose lets other computers on the network use Ollama.
	Expose bool `json:"expose"`
	// Models is where models are kept, and ModelsDefault says it's the
	// usual place.
	Models        string `json:"models"`
	ModelsDefault bool   `json:"modelsDefault,omitempty"`
	// ContextLength is how much of a conversation models see, or 0 for the
	// default for this computer, DefaultContextLength.
	ContextLength        int `json:"contextLength"`
	DefaultContextLength int `json:"defaultContextLength,omitempty"`
	// AutoUpdate downloads updates when they're out.
	AutoUpdate bool `json:"autoUpdate"`
}

// ollama returns how Ollama runs.
func (s *Server) ollama(ctx context.Context) (Ollama, error) {
	settings, err := s.Store.Settings()
	if err != nil {
		return Ollama{}, err
	}
	disabled, source, err := s.Store.CloudStatus()
	if err != nil {
		return Ollama{}, err
	}
	o := Ollama{
		Cloud:         !disabled,
		CloudLocked:   source == "env" || source == "both",
		Expose:        settings.Expose,
		Models:        settings.Models,
		ContextLength: settings.ContextLength,
		AutoUpdate:    settings.AutoUpdateEnabled,
	}
	if o.Models == "" {
		o.Models = envconfig.Models()
	}
	o.ModelsDefault = o.Models == envconfig.Models()
	ctx, cancel := context.WithTimeout(ctx, 500*time.Millisecond)
	defer cancel()
	if info, err := server.GetInferenceInfo(ctx); err == nil {
		o.DefaultContextLength = info.DefaultContextLength
	}
	return o, nil
}

// setOllama changes how Ollama runs. The server starts again for the
// settings it reads only when it starts.
func (s *Server) setOllama(o Ollama) error {
	old, err := s.Store.Settings()
	if err != nil {
		return err
	}
	// The default place for models is kept as no place, so it follows
	// OLLAMA_MODELS. A new place must be a folder.
	if o.Models == envconfig.Models() {
		o.Models = ""
	}
	if o.Models != "" && o.Models != old.Models {
		if info, err := os.Stat(o.Models); err != nil || !info.IsDir() {
			return errors.New(o.Models + " isn't a folder")
		}
	}
	if o.ContextLength < 0 {
		return errors.New("the context length can't be negative")
	}
	n := old
	n.Expose, n.Models, n.ContextLength, n.AutoUpdateEnabled = o.Expose, o.Models, o.ContextLength, o.AutoUpdate
	if err := s.Store.SetSettings(n); err != nil {
		return err
	}
	disabled, source, err := s.Store.CloudStatus()
	if err != nil {
		return err
	}
	// OLLAMA_NO_CLOUD keeps cloud off whatever the setting says.
	cloud := o.Cloud == disabled && source != "env" && source != "both"
	if cloud {
		if err := s.Store.SetCloudEnabled(o.Cloud); err != nil {
			return err
		}
	}
	if old.AutoUpdateEnabled != n.AutoUpdateEnabled && s.Host.AutoUpdate != nil {
		s.Host.AutoUpdate(n.AutoUpdateEnabled)
	}
	if (cloud || old.Expose != n.Expose || old.Models != n.Models || old.ContextLength != n.ContextLength) && s.Host.RestartServer != nil {
		s.Host.RestartServer()
	}
	return nil
}

// reset puts how Ollama runs back as it was at first. The page resets the
// models connected apps use, since an app may need to restart for it.
func (s *Server) reset(ctx context.Context) error {
	o, err := s.ollama(ctx)
	if err != nil {
		return err
	}
	o.Cloud, o.Expose, o.Models, o.ContextLength, o.AutoUpdate = true, false, "", 0, true
	return s.setOllama(o)
}

// onboarding reports whether the person still has onboarding to do.
func (s *Server) onboarding() bool {
	settings, err := s.Store.Settings()
	return err != nil || settings.OnboardingVersion < store.CurrentOnboardingVersion
}

// finishOnboarding records that the person finished onboarding, which the
// CLI sees too.
func (s *Server) finishOnboarding() error {
	settings, err := s.Store.Settings()
	if err != nil {
		return err
	}
	settings.OnboardingVersion = store.CurrentOnboardingVersion
	return s.Store.SetSettings(settings)
}
