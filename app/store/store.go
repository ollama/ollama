//go:build windows || darwin

// Package store provides a simple JSON file store for the desktop application
// to save and load data such as ollama server configuration, messages,
// login information and more.
package store

import (
	"cmp"
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/ollama/ollama/app/types/not"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/onboarding"
)

type File struct {
	Filename string `json:"filename"`
	Data     []byte `json:"data"`
}

type Message struct {
	Role              string           `json:"role"`
	Content           string           `json:"content"`
	Thinking          string           `json:"thinking"`
	Stream            bool             `json:"stream"`
	Model             string           `json:"model,omitempty"`
	Attachments       []File           `json:"attachments,omitempty"`
	ToolCalls         []ToolCall       `json:"tool_calls,omitempty"`
	ToolCall          *ToolCall        `json:"tool_call,omitempty"`
	ToolName          string           `json:"tool_name,omitempty"`
	ToolResult        *json.RawMessage `json:"tool_result,omitempty"`
	CreatedAt         time.Time        `json:"created_at"`
	UpdatedAt         time.Time        `json:"updated_at"`
	ThinkingTimeStart *time.Time       `json:"thinkingTimeStart,omitempty"`
	ThinkingTimeEnd   *time.Time       `json:"thinkingTimeEnd,omitempty"`
}

type ToolCall struct {
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

type ToolFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
	Result    any    `json:"result,omitempty"`
}

type Model struct {
	Model      string     `json:"model"`                 // Model name
	Digest     string     `json:"digest,omitempty"`      // Model digest from the registry
	ModifiedAt *time.Time `json:"modified_at,omitempty"` // When the model was last modified locally
}

type Chat struct {
	ID        string    `json:"id"`
	Messages  []Message `json:"messages"`
	Title     string    `json:"title"`
	CreatedAt time.Time `json:"created_at"`
	// UpdatedAt is when it last changed, in the list of chats.
	UpdatedAt    time.Time       `json:"updated_at"`
	BrowserState json.RawMessage `json:"browser_state,omitempty"`
	// Folder is the folder the chat works in, if it has one.
	Folder string `json:"folder,omitempty"`
	// Model is the model of its last reply, in the list of chats.
	Model string `json:"model,omitempty"`
	// ApprovalMode is how this chat reviews tool calls, either ask or auto.
	ApprovalMode string `json:"approvalMode,omitempty"`
	// Pinned chats stay at the top of the list, and Archived ones are out of it.
	Pinned   bool `json:"pinned,omitempty"`
	Archived bool `json:"archived,omitempty"`
}

// Found is a chat where some text was said, and the text around it.
type Found struct {
	ID   string `json:"id"`
	Text string `json:"text"`
}

type Settings struct {
	// Expose is a boolean that indicates if the ollama server should
	// be exposed to the network
	Expose bool

	// Browser is a boolean that indicates if the ollama server should
	// be exposed to browser windows (e.g. CORS set to allow all origins)
	Browser bool

	// Survey is a boolean that indicates if the user allows anonymous
	// inference information to be shared with Ollama
	Survey bool

	// Models is a string that contains the models to load on startup
	Models string

	// TODO(parthsareen): temporary for experimentation
	// Agent indicates if the app should use multi-turn tools to fulfill user requests
	Agent bool

	// Tools indicates if the app should use single-turn tools to fulfill user requests
	Tools bool

	// WorkingDir specifies the working directory for all agent operations
	WorkingDir string

	// ContextLength specifies the context length for the ollama server (using OLLAMA_CONTEXT_LENGTH)
	ContextLength int

	// TurboEnabled indicates if Ollama Turbo features are enabled
	TurboEnabled bool

	// Maps gpt-oss specific frontend name' BrowserToolEnabled' to db field 'websearch_enabled'
	WebSearchEnabled bool

	// ThinkEnabled indicates if thinking is enabled
	ThinkEnabled bool

	// ThinkLevel indicates the level of thinking to use for models that support multiple levels
	ThinkLevel string

	// SelectedModel stores the last model that the user selected
	SelectedModel string

	// SidebarOpen indicates if the chat sidebar is open
	SidebarOpen bool

	// LastHomeView is retained for settings compatibility and resolves to chat.
	LastHomeView string

	// OnboardingVersion stores the latest onboarding flow the user has completed.
	OnboardingVersion int

	// AutoUpdateEnabled indicates if automatic updates should be downloaded
	AutoUpdateEnabled bool

	// Appearance is light or dark, or empty to match the system.
	Appearance string

	// DeveloperMode shows the API request behind each reply.
	DeveloperMode bool
}

const CurrentOnboardingVersion = onboarding.CurrentVersion

type Store struct {
	// DBPath overrides the database path. Custom stores keep their shared
	// onboarding record alongside the database, isolated from the user's state.
	DBPath string

	// dbMu protects database initialization only
	dbMu sync.Mutex
	db   *database
}

var defaultDBPath = onboarding.AppDatabasePath()

// legacyConfigPath is the path to the old config.json file
var legacyConfigPath = func() string {
	switch runtime.GOOS {
	case "windows":
		return filepath.Join(os.Getenv("LOCALAPPDATA"), "Ollama", "config.json")
	case "darwin":
		return filepath.Join(os.Getenv("HOME"), "Library", "Application Support", "Ollama", "config.json")
	default:
		return filepath.Join(os.Getenv("HOME"), ".ollama", "config.json")
	}
}()

// legacyData represents the old config.json structure (only fields we need to migrate)
type legacyData struct {
	ID           string `json:"id"`
	FirstTimeRun bool   `json:"first-time-run"`
}

func (s *Store) ensureDB() error {
	s.dbMu.Lock()
	defer s.dbMu.Unlock()

	if s.db != nil {
		return nil
	}

	dbPath := s.DBPath
	if dbPath == "" {
		dbPath = defaultDBPath
	}

	// Ensure directory exists
	if err := os.MkdirAll(filepath.Dir(dbPath), 0o755); err != nil {
		return fmt.Errorf("create db directory: %w", err)
	}

	database, err := newDatabase(dbPath)
	if err != nil {
		return fmt.Errorf("open database: %w", err)
	}

	// Only publish a fully initialized database. A later caller can retry
	// if another writer prevented startup or a migration failed.
	if err := s.initSettings(database); err != nil {
		database.conn.Close()
		return err
	}
	s.db = database
	return nil
}

func (s *Store) initSettings(database *database) error {
	id, err := database.getID()
	if err != nil {
		return err
	}
	if id == "" {
		u, err := uuid.NewV7()
		if err != nil {
			return fmt.Errorf("generate device ID: %w", err)
		}
		if err := database.setID(u.String()); err != nil {
			return err
		}
	}

	// Check if we need to migrate from config.json
	migrated, err := database.isConfigMigrated()
	if err != nil {
		return err
	}
	if !migrated {
		if err := s.migrateFromConfig(database); err != nil {
			return fmt.Errorf("migrate from config.json: %w", err)
		}
	}

	// Run one-time migration from legacy airplane_mode behavior.
	if err := s.migrateCloudSetting(database); err != nil {
		return fmt.Errorf("migrate cloud setting: %w", err)
	}

	return nil
}

// migrateCloudSetting migrates legacy airplane_mode into server.json exactly once.
// After this, cloud state is sourced from server.json OR OLLAMA_NO_CLOUD.
func (s *Store) migrateCloudSetting(database *database) error {
	migrated, err := database.isCloudSettingMigrated()
	if err != nil {
		return err
	}
	if migrated {
		return nil
	}

	airplaneMode, err := database.getAirplaneMode()
	if err != nil {
		return err
	}

	if airplaneMode {
		if err := setCloudEnabled(false); err != nil {
			return fmt.Errorf("migrate airplane_mode to cloud disabled: %w", err)
		}
	}

	if err := database.setCloudSettingMigrated(true); err != nil {
		return err
	}

	return nil
}

// migrateFromConfig attempts to migrate ID and FirstTimeRun from config.json
func (s *Store) migrateFromConfig(database *database) error {
	b, err := os.ReadFile(legacyConfigPath)
	if os.IsNotExist(err) {
		return database.setConfigMigrated(true)
	}
	if err != nil {
		// An unreadable legacy file needn't block startup. Leave it
		// unmarked so the next launch can try again.
		slog.Warn("failed to read legacy config.json", "error", err)
		return nil
	}

	var legacy legacyData
	if err := json.Unmarshal(b, &legacy); err != nil {
		// If we can't parse it, just mark as migrated and move on
		slog.Warn("failed to parse legacy config.json", "error", err)
		return database.setConfigMigrated(true)
	}

	// Migrate the ID if present
	if legacy.ID != "" {
		if err := database.setID(legacy.ID); err != nil {
			return fmt.Errorf("migrate device ID: %w", err)
		}
		slog.Info("migrated device ID from config.json")
	}

	hasCompleted := legacy.FirstTimeRun // If old FirstTimeRun is true, it means first run was completed
	if err := database.setHasCompletedFirstRun(hasCompleted); err != nil {
		return fmt.Errorf("migrate first time run: %w", err)
	}
	if hasCompleted {
		settings, err := database.getSettings()
		if err != nil {
			return fmt.Errorf("read settings for onboarding migration: %w", err)
		}
		settings.OnboardingVersion = CurrentOnboardingVersion
		if err := database.setSettings(settings); err != nil {
			return fmt.Errorf("migrate onboarding completion: %w", err)
		}
	}
	slog.Info("migrated first run status from config.json", "hasCompleted", hasCompleted)

	// Mark as migrated
	if err := database.setConfigMigrated(true); err != nil {
		return fmt.Errorf("mark config as migrated: %w", err)
	}

	slog.Info("successfully migrated settings from config.json")
	return nil
}

func (s *Store) ID() (string, error) {
	if err := s.ensureDB(); err != nil {
		return "", err
	}

	return s.db.getID()
}

func (s *Store) HasCompletedFirstRun() (bool, error) {
	if err := s.ensureDB(); err != nil {
		return false, err
	}

	return s.db.getHasCompletedFirstRun()
}

func (s *Store) SetHasCompletedFirstRun(hasCompleted bool) error {
	if err := s.ensureDB(); err != nil {
		return err
	}

	return s.db.setHasCompletedFirstRun(hasCompleted)
}

func (s *Store) Settings() (Settings, error) {
	if err := s.ensureDB(); err != nil {
		return Settings{}, fmt.Errorf("load settings: %w", err)
	}

	settings, err := s.db.getSettings()
	if err != nil {
		return Settings{}, err
	}
	if err := s.syncOnboarding(&settings); err != nil {
		return Settings{}, fmt.Errorf("load shared onboarding state: %w", err)
	}

	settings.Models = cmp.Or(settings.Models, envconfig.Models())

	if settings.LastHomeView == "" {
		settings.LastHomeView = "chat"
	}

	return settings, nil
}

func (s *Store) SetSettings(settings Settings) error {
	if err := s.ensureDB(); err != nil {
		return err
	}

	// The default place for models is kept as none, so it follows OLLAMA_MODELS.
	if settings.Models == envconfig.Models() {
		settings.Models = ""
	}
	if err := s.db.setSettings(settings); err != nil {
		return err
	}
	if settings.OnboardingVersion >= CurrentOnboardingVersion {
		return s.syncOnboarding(&settings)
	}
	return nil
}

func (s *Store) onboardingState() onboarding.State {
	if s.DBPath != "" {
		return onboarding.State{Dir: filepath.Dir(s.DBPath)}
	}
	return onboarding.State{}
}

func (s *Store) syncOnboarding(settings *Settings) error {
	state := s.onboardingState()
	if settings.OnboardingVersion >= CurrentOnboardingVersion {
		// Migrate existing app completion so the CLI recognizes it too.
		// SQLite is already saved; publishing the shared record is best-effort.
		if err := state.Complete(); err != nil {
			slog.Warn("could not share onboarding completion", "error", err)
		}
		return nil
	}
	completed, err := state.Completed()
	if err != nil {
		slog.Warn("could not read shared onboarding completion", "error", err)
		return nil
	}
	if !completed {
		return nil
	}
	if err := s.db.markOnboardingCompleted(); err != nil {
		return err
	}
	settings.OnboardingVersion = CurrentOnboardingVersion
	return nil
}

func (s *Store) Chats() ([]Chat, error) {
	if err := s.ensureDB(); err != nil {
		return nil, err
	}

	return s.db.getAllChats()
}

func (s *Store) Chat(id string) (*Chat, error) {
	if err := s.ensureDB(); err != nil {
		return nil, err
	}

	chat, err := s.db.getChat(id)
	if err != nil {
		return nil, fmt.Errorf("%w: chat %s", not.Found, id)
	}

	return chat, nil
}

// SetChat keeps a chat. from is its first message that may have changed since it
// was last kept, so what's before it isn't written again.
func (s *Store) SetChat(chat Chat, from int) error {
	if err := s.ensureDB(); err != nil {
		return err
	}

	return s.db.saveChat(chat, from)
}

// UpdateChatMetadata leaves the original messages and attachments untouched.
func (s *Store) UpdateChatMetadata(chat Chat) error {
	if err := s.ensureDB(); err != nil {
		return err
	}
	return s.db.updateChatMetadata(chat)
}

// SearchChats finds the chats where the person or a model said something, as it
// was last said in each, in no order.
func (s *Store) SearchChats(text string) ([]Found, error) {
	if err := s.ensureDB(); err != nil {
		return nil, err
	}
	return s.db.searchChats(text)
}

func (s *Store) DeleteChat(id string) error {
	if err := s.ensureDB(); err != nil {
		return err
	}

	// Delete from database
	if err := s.db.deleteChat(id); err != nil {
		return fmt.Errorf("%w: chat %s", not.Found, id)
	}

	// Also delete the images the Ollama app kept for the chat.
	dbPath := cmp.Or(s.DBPath, defaultDBPath)
	chatImgDir := filepath.Join(filepath.Dir(dbPath), "cache", "images", id)
	if err := os.RemoveAll(chatImgDir); err != nil {
		// Log error but don't fail the deletion
		slog.Warn("failed to delete chat images", "chat_id", id, "error", err)
	}

	return nil
}

func (s *Store) WindowSize() (int, int, error) {
	if err := s.ensureDB(); err != nil {
		return 0, 0, err
	}

	return s.db.getWindowSize()
}

func (s *Store) SetWindowSize(width, height int) error {
	if err := s.ensureDB(); err != nil {
		return err
	}

	return s.db.setWindowSize(width, height)
}

func (s *Store) Close() error {
	s.dbMu.Lock()
	defer s.dbMu.Unlock()

	if s.db != nil {
		return s.db.Close()
	}
	return nil
}
