//go:build windows || darwin || linux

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
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/envconfig"
)

// Prefs are the defaults for new chats and the settings shared by all chats.
// Each chat chooses its own approval mode.
type Prefs struct {
	Model  string `json:"model"`
	Effort string `json:"effort"`
	// Earlier versions saved a separate switch for models with on/off thinking.
	thinkEnabled bool
	WebSearch    bool `json:"webSearch"`
	Agent        bool `json:"agent"`
	// Developer shows what each reply sent, and how it went.
	Developer bool `json:"developer"`
	// Appearance is light or dark, or empty for the computer's own.
	Appearance string `json:"appearance"`
}

// auto says whether Auto works with a model. Cloud models use a cloud reviewer.
// A local model needs enough parameters and context to review its own calls.
func (s *Server) auto(ctx context.Context, model string) bool {
	if catalog.IsCloud(model) {
		return true
	}
	show, err := s.Client.Show(ctx, &api.ShowRequest{Model: model})
	if err != nil {
		return false
	}
	window, allocated := s.chats.window(ctx, show, model, false)
	if allocated == 0 {
		// It isn't loaded, so this is what it will be loaded with.
		o, err := s.ollama(ctx)
		if err != nil {
			return false
		}
		allocated = min(window, cmp.Or(o.ContextLength, o.DefaultContextLength))
	}
	return agent.DefaultReviewer(model, false, allocated, show) != ""
}

// prefs reads the saved prefs, with defaults for anything missing. With no
// model saved, it suggests one this computer runs well.
func (s *Server) prefs(ctx context.Context) Prefs {
	p := s.saved()
	if p.Model != "" && !s.cloudOff(p.Model) {
		return p
	}
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	c, err := s.catalog(ctx)
	if err != nil {
		p.Model = cmp.Or(p.Model, "gemma4:12b")
		return p
	}
	// A cloud model needs an explicit choice, even when nothing fits.
	if m, ok := c.Suggested(); p.Model == "" && ok && !m.Cloud {
		p.Model = m.Name
	} else {
		p.Model = here(c)
	}
	return p
}

// cloudOff says a model can't run, as it's in the cloud, which is off.
func (s *Server) cloudOff(model string) bool {
	if !catalog.IsCloud(model) {
		return false
	}
	off, _, err := s.Store.CloudStatus()
	return err == nil && off
}

// here is a model on this computer to use instead of one in the cloud: a
// recommended one that's here, or else any that's here, or else the first
// recommended one to download.
func here(c catalog.Catalog) string {
	for _, m := range c.All() {
		if !m.Cloud && m.Installed {
			return m.Name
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
	return savedPrefs(settings)
}

func savedPrefs(settings store.Settings) Prefs {
	level := settings.ThinkLevel
	if level == "" && settings.ThinkEnabled {
		level = "on"
	}
	return Prefs{
		Model: settings.SelectedModel, Effort: level, thinkEnabled: settings.ThinkEnabled,
		WebSearch: settings.WebSearchEnabled, Agent: settings.Agent,
		Developer: settings.DeveloperMode, Appearance: settings.Appearance,
	}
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

// setPrefs saves the prefs, or those of them the page changes, and has the chats
// use them. One it doesn't is as it was saved, such as the model, which may not be
// the one in use.
func (s *Server) setPrefs(change json.RawMessage) error {
	s.settingsMu.Lock()
	defer s.settingsMu.Unlock()
	settings, err := s.Store.Settings()
	if err != nil {
		return err
	}
	old := savedPrefs(settings)
	p := old
	if err := decode(change, &p); err != nil {
		return err
	}
	if p.Model == "" && old.Model != "" {
		return errors.New("choose a model")
	}
	if p.Appearance != "" && p.Appearance != "light" && p.Appearance != "dark" {
		return errors.New("choose light or dark")
	}
	settings.SelectedModel = p.Model
	if p.Effort != old.Effort {
		settings.ThinkLevel = p.Effort
		if p.Effort == "on" || p.Effort == "off" {
			settings.ThinkEnabled = p.Effort == "on"
		}
	}
	settings.WebSearchEnabled, settings.Agent = p.WebSearch, p.Agent
	settings.Appearance, settings.DeveloperMode = p.Appearance, p.Developer
	if err := s.Store.SetSettings(settings); err != nil {
		return err
	}
	s.chats.setPrefs(savedPrefs(settings))
	if p.Appearance != old.Appearance && s.Host.Appearance != nil {
		s.Host.Appearance(p.Appearance)
	}
	return nil
}

// LoginItem is kept by the operating system. SetEnabled leaves locked items alone.
type LoginItem interface {
	Status() (LoginStatus, error)
	SetEnabled(bool) error
}

type LoginStatus struct {
	Enabled bool `json:"enabled"`
	// Locked means the person must allow startup in the system settings.
	Locked bool `json:"locked,omitempty"`
}

// A missing login item after setup can mean the person removed it in the OS.
func (s *Server) setupLoginItem() error {
	if s.Host.LoginItem == nil {
		return nil
	}
	done, err := s.Store.HasCompletedFirstRun()
	if err != nil || done {
		return err
	}
	return s.setStartAtLogin(true)
}

// Retry a failed first run on the next launch unless the person has since
// chosen a setting or the OS requires their approval.
func (s *Server) setStartAtLogin(enabled bool) error {
	if err := s.Host.LoginItem.SetEnabled(enabled); err != nil {
		return err
	}
	return s.Store.SetHasCompletedFirstRun(true)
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
	// ManagedBy is who runs the server, on Linux. ReadOnly says the app
	// can't change how it runs.
	ManagedBy string `json:"managedBy,omitempty"`
	ReadOnly  bool   `json:"readOnly,omitempty"`
}

// shownOllama is how Ollama runs, with who runs it. Asking takes a moment,
// so only Settings does.
func (s *Server) shownOllama(ctx context.Context) (Ollama, error) {
	o, err := s.ollama(ctx)
	if err == nil && s.Host.ServerStatus != nil {
		o.ManagedBy, o.ReadOnly = s.Host.ServerStatus(ctx)
	}
	return o, err
}

var errReadOnly = errors.New("Ollama is managed outside the app, so this can't be changed here")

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
	o := ollamaSettings(settings, disabled, source)
	ctx, cancel := context.WithTimeout(ctx, 500*time.Millisecond)
	defer cancel()
	if info, err := logged(ctx); err == nil {
		o.DefaultContextLength = info.DefaultContextLength
	}
	return o, nil
}

func ollamaSettings(settings store.Settings, disabled bool, source string) Ollama {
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
	return o
}

// setOllama applies just the fields the person changed. A nil change resets
// the server, update and login settings to their defaults.
func (s *Server) setOllama(change json.RawMessage) error {
	s.settingsMu.Lock()
	defer s.settingsMu.Unlock()
	old, err := s.Store.Settings()
	if err != nil {
		return err
	}
	// Read both sources before saving. Otherwise a retry sees the new
	// database values and skips the restart that never happened.
	disabled, source, err := s.Store.CloudStatus()
	if err != nil {
		return err
	}
	readOnly := false
	if s.Host.ServerStatus != nil {
		_, readOnly = s.Host.ServerStatus(context.Background())
	}
	// A reset leaves a server the app can't change as it is.
	if readOnly && change == nil {
		if s.Host.LoginItem != nil {
			return s.setStartAtLogin(true)
		}
		return nil
	}
	o := Ollama{Cloud: true, AutoUpdate: true}
	if change != nil {
		o = ollamaSettings(old, disabled, source)
		if err := decode(change, &o); err != nil {
			return err
		}
	}
	// A new place for models must be a folder. None is the default one.
	o.Models = cmp.Or(o.Models, envconfig.Models())
	if o.Models != old.Models && o.Models != envconfig.Models() {
		if info, err := os.Stat(o.Models); err != nil || !info.IsDir() {
			return errors.New(o.Models + " isn't a folder")
		}
	}
	if o.ContextLength < 0 {
		return errors.New("the context window can't be negative")
	}
	if readOnly && (o.Expose != old.Expose || o.Models != cmp.Or(old.Models, envconfig.Models()) ||
		o.ContextLength != old.ContextLength || o.Cloud == disabled) {
		return errReadOnly
	}
	n := old
	n.Expose, n.Models, n.ContextLength, n.AutoUpdateEnabled = o.Expose, o.Models, o.ContextLength, o.AutoUpdate
	if err := s.Store.SetSettings(n); err != nil {
		return err
	}
	// Apply the committed settings even if the separate cloud write fails.
	restart := old.Expose != n.Expose || old.Models != n.Models || old.ContextLength != n.ContextLength
	if o.Cloud == disabled && source != "env" && source != "both" {
		err = s.Store.SetCloudEnabled(o.Cloud)
		restart = restart || err == nil
	}
	if old.AutoUpdateEnabled != n.AutoUpdateEnabled && s.Host.AutoUpdate != nil {
		s.Host.AutoUpdate(n.AutoUpdateEnabled)
	}
	if restart && s.Host.RestartServer != nil {
		s.Host.RestartServer()
	}
	if change == nil && err == nil && s.Host.LoginItem != nil {
		return s.setStartAtLogin(true)
	}
	return err
}

// onboarding reports whether the person still has onboarding to do.
func (s *Server) onboarding() bool {
	settings, err := s.Store.Settings()
	return err != nil || settings.OnboardingVersion < store.CurrentOnboardingVersion
}

// finishOnboarding records that the person finished onboarding, which the
// CLI sees too.
func (s *Server) finishOnboarding() error {
	s.settingsMu.Lock()
	defer s.settingsMu.Unlock()
	settings, err := s.Store.Settings()
	if err != nil {
		return err
	}
	settings.OnboardingVersion = store.CurrentOnboardingVersion
	return s.Store.SetSettings(settings)
}
