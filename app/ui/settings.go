//go:build windows || darwin

package ui

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"time"

	"github.com/ollama/ollama/app/catalog"
	"github.com/ollama/ollama/app/server"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/envconfig"
)

// Prefs are what new messages run with: the model and how hard it thinks,
// when tools ask (ask or auto), and the folder chats work in. They're kept
// where the Ollama app kept the model, thinking level and working folder;
// the mode is kept with the app's chat settings.
type Prefs struct {
	Model  string `json:"model"`
	Effort string `json:"effort"`
	Mode   string `json:"mode"`
	Folder string `json:"folder"`
}

// policy is the mode tools run in: Auto only with a cloud model, as its
// reviewer runs in Ollama Cloud, and what a model on this computer does
// should stay on it; Ask otherwise.
func (p Prefs) policy() string {
	if p.Mode == "auto" && !catalog.IsCloud(p.Model) {
		return "ask"
	}
	return p.Mode
}

// prefs reads the saved prefs, with defaults for anything missing or no
// longer valid, such as a folder that's gone. With no model saved, it
// suggests one this computer runs well.
func (s *Server) prefs(ctx context.Context) Prefs {
	p := s.saved()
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

// saved reads the saved prefs, leaving the model empty if none is saved.
func (s *Server) saved() Prefs {
	settings, _ := s.Store.Settings()
	p := Prefs{Model: settings.SelectedModel, Effort: settings.ThinkLevel, Folder: settings.WorkingDir, Mode: "ask"}
	if data, err := s.Store.ChatSettings(); err == nil && len(data) > 0 {
		var saved struct {
			Mode string `json:"mode"`
		}
		if json.Unmarshal(data, &saved) == nil && (saved.Mode == "ask" || saved.Mode == "auto") {
			p.Mode = saved.Mode
		}
	}
	if info, err := os.Stat(p.Folder); p.Folder == "" || err != nil || !info.IsDir() {
		p.Folder, _ = os.UserHomeDir()
	}
	return p
}

// setPrefs saves the prefs and has the chats use them.
func (s *Server) setPrefs(p Prefs) error {
	if p.Model == "" {
		return errors.New("choose a model")
	}
	if p.Mode != "ask" && p.Mode != "auto" {
		return errors.New("choose Ask or Auto")
	}
	if info, err := os.Stat(p.Folder); err != nil || !info.IsDir() {
		return errors.New(p.Folder + " isn't a folder")
	}
	settings, err := s.Store.Settings()
	if err != nil {
		return err
	}
	settings.SelectedModel, settings.ThinkLevel, settings.WorkingDir = p.Model, p.Effort, p.Folder
	if err := s.Store.SetSettings(settings); err != nil {
		return err
	}
	// The chat settings may hold other apps' settings too, so only the mode
	// changes.
	saved := map[string]any{}
	if data, err := s.Store.ChatSettings(); err == nil && len(data) > 0 {
		json.Unmarshal(data, &saved)
	}
	saved["mode"] = p.Mode
	data, err := json.Marshal(saved)
	if err != nil {
		return err
	}
	if err := s.Store.SetChatSettings(data); err != nil {
		return err
	}
	s.chats.setMode(p.policy())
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

// reset puts how Ollama runs back as it was at first. The context length
// stays, as it always has. The page resets the models connected apps use,
// since an app may need to restart for it.
func (s *Server) reset(ctx context.Context) error {
	o, err := s.ollama(ctx)
	if err != nil {
		return err
	}
	o.Cloud, o.Expose, o.Models, o.AutoUpdate = true, false, "", true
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
