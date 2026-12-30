package launch

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/config"
	"github.com/ollama/ollama/cmd/internal/fileutil"
	"github.com/ollama/ollama/envconfig"
)

const (
	claudeDesktopIntegrationName = "claude-desktop"
	claudeDesktopBundleID        = "com.anthropic.claudefordesktop"
	claudeDesktopProfileName     = "Ollama"
	claudeDesktopProfileID       = "00000000-0000-4000-8000-000000000114"
	claudeDesktopModelLabel      = "Ollama Cloud"
	claudeDesktopSuccessMessage  = "Claude Desktop profile changed to Ollama. Keep Ollama open while you use it."
	claudeDesktopRestoreMessage  = "To restore the usual Claude profile, run: ollama launch claude-desktop --restore"
	claudeDesktopRestoredMessage = "Claude Desktop restored to the usual Claude profile."
)

// Cowork needs unrestricted egress for user-configured plugins and MCP servers.
// Restore removes this override with the rest of the Ollama profile settings.
var claudeDesktopEgressHosts = []string{"*"}

// Earlier versions of the Mac app ran a gateway here for Claude Desktop.
const claudeDesktopAppAddr = "127.0.0.1:11435"

// claudeDesktopModel is a model in Claude Desktop's settings. Claude only takes its own
// names, so it shows the label, which is the one that answers.
type claudeDesktopModel struct {
	Name            string `json:"name"`
	Label           string `json:"labelOverride"`
	FamilyTier      string `json:"anthropicFamilyTier"`
	IsFamilyDefault bool   `json:"isFamilyDefault,omitempty"`
}

var claudeDesktopNames = []claudeDesktopModel{
	{Name: "claude-fable-5", FamilyTier: "fable", IsFamilyDefault: true},
	{Name: "claude-opus-5", FamilyTier: "opus", IsFamilyDefault: true},
	{Name: "claude-sonnet-5", FamilyTier: "sonnet", IsFamilyDefault: true},
	{Name: "claude-haiku-4-5-20251001", FamilyTier: "haiku", IsFamilyDefault: true},
	{Name: "claude-sonnet-4-6", FamilyTier: "sonnet"},
}

var (
	claudeDesktopGOOS           = runtime.GOOS
	claudeDesktopUserHome       = os.UserHomeDir
	claudeDesktopStat           = os.Stat
	claudeDesktopOpenApp        = defaultClaudeDesktopOpenApp
	claudeDesktopOpenAppPath    = defaultClaudeDesktopOpenAppPath
	claudeDesktopQuitApp        = defaultClaudeDesktopQuitApp
	claudeDesktopIsRunning      = defaultClaudeDesktopRunning
	claudeDesktopRunningAppPath = defaultClaudeDesktopRunningAppPath
	claudeDesktopGlob           = filepath.Glob
	claudeDesktopRecommended    = "https://ollama.com/api/experimental/model-recommendations?app=claude-desktop"
)

// ClaudeDesktop configures and launches Claude Desktop in third-party
// inference mode using Ollama's server.
type ClaudeDesktop struct {
	models []claudeDesktopModel // for it to show, and start with the first
}

func (c *ClaudeDesktop) String() string { return "Claude Desktop" }

func (c *ClaudeDesktop) Supported() error { return claudeDesktopSupported() }

func (c *ClaudeDesktop) Paths() []string {
	return nil
}

func (c *ClaudeDesktop) AutodiscoveredModel() string {
	return claudeDesktopModelLabel
}

// UsesOllamaCloud reports whether the model it starts with takes signing in.
func (c *ClaudeDesktop) UsesOllamaCloud() bool {
	return len(c.models) == 0 || isCloudModelName(c.models[0].Label)
}

// ConfigureAutodiscovery points Claude Desktop at Ollama's server and names its models.
func (c *ClaudeDesktop) ConfigureAutodiscovery() error {
	if err := claudeDesktopSupported(); err != nil {
		return err
	}
	ollama := envconfig.ConnectableHost()
	if !claudeDesktopLocalServer(ollama) {
		return fmt.Errorf("Claude Desktop needs Ollama on this computer, not at %s", ollama)
	}
	autoMode, err := claudeDesktopAutoModePreference()
	if err != nil {
		return err
	}
	targets, err := claudeDesktopTargetPaths()
	if err != nil {
		return err
	}
	return configureClaudeDesktopTargets(targets, ollama.String(), "ollama", autoMode, c.models)
}

func (c *ClaudeDesktop) RestoreHint() string {
	return claudeDesktopRestoreMessage
}

func (c *ClaudeDesktop) ConfigurationSuccessMessage() string {
	return claudeDesktopSuccessMessage + "\n" + claudeDesktopRestoreMessage
}

func (c *ClaudeDesktop) RestoreSuccessMessage() string {
	return claudeDesktopRestoredMessage
}

// AutodiscoveryConfigured is false, so that each launch names its models again.
func (c *ClaudeDesktop) AutodiscoveryConfigured() bool { return false }

func claudeDesktopLocalServer(server *url.URL) bool {
	host := server.Hostname()
	return host == "localhost" || net.ParseIP(host).IsLoopback()
}

// UsesOllamaGateway reports whether the active profile still needs to move
// from the Mac app's old gateway to Ollama's server.
func (c *ClaudeDesktop) UsesOllamaGateway() bool {
	_, profile := legacyClaudeDesktopProfile()
	return profile != nil
}

// PrepareMigration resolves the models before offering to quit Claude.
// Before v0.40.15 the gateway supplied them, which can require a network
// request if the person didn't pick any.
func (c *ClaudeDesktop) PrepareMigration() error {
	_, profile := legacyClaudeDesktopProfile()
	if profile == nil || len(claudeDesktopProfileModels(profile)) > 0 {
		return nil
	}
	models, err := earlierClaudeDesktopModels()
	if err != nil {
		return err
	}
	c.models = models
	return nil
}

func claudeDesktopProfileModels(profile map[string]any) []claudeDesktopModel {
	var models []claudeDesktopModel
	for _, entry := range claudeDesktopAnySlice(profile["inferenceModels"]) {
		m, _ := entry.(map[string]any)
		name, _ := m["name"].(string)
		label, _ := m["labelOverride"].(string)
		if name != "" && label != "" {
			models = append(models, claudeDesktopModel{Name: name, Label: label})
		}
	}
	return models
}

// MoveToServer updates only the old profile's routing. Read it again after
// Claude quits, since it saves settings on exit and may have switched profiles.
func (c *ClaudeDesktop) MoveToServer() error {
	path, profile := legacyClaudeDesktopProfile()
	if profile == nil {
		return nil
	}
	models := claudeDesktopProfileModels(profile)
	if len(models) == 0 {
		if len(c.models) == 0 {
			return errors.New("Claude Desktop's model list changed during migration")
		}
		models = c.models
		profile["inferenceModels"] = models
	}
	headers, _ := profile["inferenceCustomHeaders"].(map[string]any)
	if headers == nil {
		headers = map[string]any{}
	}
	headers["X-Ollama-Models"] = claudeDesktopModelHeader(models)
	profile["inferenceCustomHeaders"] = headers
	profile["inferenceGatewayBaseUrl"] = envconfig.ConnectableHost().String()
	return writeClaudeDesktopJSON(path, profile)
}

func (c *ClaudeDesktop) Onboard() error {
	return config.MarkIntegrationOnboarded(claudeDesktopIntegrationName)
}

// claudeDesktopModels returns the models for Claude Desktop: those ollama.com
// recommends, with the one asked for, if any, first and in place of the last. Without
// a plan for those, it's only the one asked for.
func claudeDesktopModels(model string, cloud bool) ([]claudeDesktopModel, error) {
	labels := map[string]string{}
	if cloud {
		recommended, err := recommendedClaudeDesktopModels()
		if err != nil && model == "" {
			return nil, errors.New("couldn't get the recommended models from ollama.com; check your connection and try again")
		}
		maps.Copy(labels, recommended)
	}
	if model != "" && !slices.Contains(slices.Collect(maps.Values(labels)), model) {
		// Auto mode works with these two, and checks each action with Sonnet 5.
		name := "claude-sonnet-4-6"
		if len(labels) == 0 {
			name = "claude-sonnet-5"
		}
		labels[name] = model
	}
	models := labelClaudeDesktopModels(labels)
	if i := slices.IndexFunc(models, func(m claudeDesktopModel) bool { return m.Label == model }); i > 0 {
		models = slices.Concat(models[i:i+1], models[:i], models[i+1:])
	}
	return models, nil
}

func recommendedClaudeDesktopModels() (map[string]string, error) {
	resp, err := (&http.Client{Timeout: 3 * time.Second}).Get(claudeDesktopRecommended)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var recommended struct {
		Mappings map[string]api.ModelRecommendationMapping `json:"mappings"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&recommended); err != nil {
		return nil, err
	}
	labels := map[string]string{}
	for _, claude := range claudeDesktopNames {
		if model := recommended.Mappings[claude.Name].Model; isCloudModelName(model) {
			labels[claude.Name] = model
		} else if model != "" {
			labels[claude.Name] = model + ":cloud"
		}
	}
	if len(labels) == 0 {
		return nil, errors.New(resp.Status)
	}
	return labels, nil
}

// earlierClaudeDesktopModels returns the models someone picked in an earlier version of
// the Ollama app, or else the recommended ones, as it gave them.
func earlierClaudeDesktopModels() ([]claudeDesktopModel, error) {
	if saved, err := config.LoadIntegration(claudeDesktopIntegrationName); err == nil {
		if models := labelClaudeDesktopModels(saved.Aliases); len(models) > 0 {
			return models, nil
		}
	}
	return claudeDesktopModels("", true)
}

func labelClaudeDesktopModels(labels map[string]string) []claudeDesktopModel {
	var models []claudeDesktopModel
	for _, m := range claudeDesktopNames {
		if m.Label = labels[m.Name]; m.Label != "" {
			models = append(models, m)
		}
	}
	return models
}

// claudeDesktopModelHeader tells the server which model to use for each name.
func claudeDesktopModelHeader(models []claudeDesktopModel) string {
	names := map[string]string{}
	for _, m := range models {
		names[m.Name] = m.Label
	}
	header, _ := json.Marshal(names)
	return string(header)
}

func claudeDesktopAutoModePreference() (bool, error) {
	integrationConfig, err := config.LoadIntegration(claudeDesktopIntegrationName)
	if errors.Is(err, os.ErrNotExist) {
		return true, nil
	}
	if err != nil {
		return false, fmt.Errorf("load Claude Desktop auto mode preference: %w", err)
	}
	if integrationConfig.AutoMode == nil {
		return true, nil
	}
	return *integrationConfig.AutoMode, nil
}

func (c *ClaudeDesktop) RequiresInteractiveOnboarding() bool {
	return false
}

func (c *ClaudeDesktop) SkipModelReadiness() bool {
	return true
}

func (c *ClaudeDesktop) Run(_ string, _ []LaunchModel, args []string) error {
	if err := claudeDesktopSupported(); err != nil {
		return err
	}
	if len(args) > 0 {
		return errors.New("claude-desktop does not accept extra arguments")
	}
	return claudeDesktopLaunchOrRestart("Restart Claude Desktop to use Ollama?", c.ConfigureAutodiscovery)
}

func (c *ClaudeDesktop) Restore() error {
	if err := claudeDesktopRestoreSupported(); err != nil {
		return err
	}
	targets, err := claudeDesktopTargetPaths()
	if err != nil {
		return err
	}

	if err := restoreClaudeDesktopTargets(targets); err != nil {
		return err
	}
	return claudeDesktopLaunchOrRestart("Restart Claude Desktop to use the usual Claude profile?", func() error {
		return restoreClaudeDesktopTargets(targets)
	})
}

func configureClaudeDesktopTargets(targets claudeDesktopTargets, baseURL, apiKey string, autoMode bool, models []claudeDesktopModel) error {
	for _, target := range targets.thirdPartyProfiles {
		if err := writeClaudeDesktopGatewayProfile(target.profile, baseURL, apiKey, true, autoMode, models); err != nil {
			return err
		}
		if err := writeClaudeDesktopMeta(target.meta, claudeDesktopProfileID, claudeDesktopProfileName); err != nil {
			return err
		}
		if err := writeClaudeDesktopDeploymentMode(target.desktopConfig, "3p"); err != nil {
			return err
		}
	}
	for _, path := range targets.normalConfigs {
		if err := writeClaudeDesktopDeploymentMode(path, "3p"); err != nil {
			return err
		}
	}
	return nil
}

func restoreClaudeDesktopTargets(targets claudeDesktopTargets) error {
	for _, path := range targets.normalConfigs {
		if err := writeClaudeDesktopDeploymentMode(path, "1p"); err != nil {
			return err
		}
	}
	for _, target := range targets.thirdPartyProfiles {
		if err := writeClaudeDesktopDeploymentMode(target.desktopConfig, "1p"); err != nil {
			return err
		}
		if err := restoreClaudeDesktopMeta(target.meta); err != nil {
			return err
		}
		if err := restoreClaudeDesktopOllamaProfile(target.profile); err != nil {
			return err
		}
	}
	return nil
}

func claudeDesktopSupported() error {
	if claudeDesktopGOOS == "darwin" {
		return nil
	}
	return errors.New("Claude Desktop launch is only supported on macOS")
}

func claudeDesktopRestoreSupported() error {
	if claudeDesktopGOOS == "darwin" || claudeDesktopGOOS == "windows" {
		return nil
	}
	return errors.New("Claude Desktop restore is only supported on macOS and Windows")
}

// ClaudeDesktopInstalled reports whether Claude Desktop is installed.
func ClaudeDesktopInstalled() bool {
	if claudeDesktopGOOS == "darwin" {
		return claudeDesktopAppPath() != ""
	}
	if claudeDesktopGOOS != "windows" {
		return false
	}
	running, _ := claudeDesktopIsRunning(context.Background())
	if claudeDesktopAppPath() != "" || running {
		return true
	}
	for _, dir := range claudeDesktopProfileDirCandidates(false) {
		if _, err := claudeDesktopStat(dir); err == nil {
			return true
		}
	}
	return false
}

func claudeDesktopAppPath() string {
	if claudeDesktopGOOS != "darwin" && claudeDesktopGOOS != "windows" {
		return ""
	}
	for _, path := range claudeDesktopAppCandidates() {
		if _, err := claudeDesktopStat(path); err == nil {
			return path
		}
	}
	return ""
}

func claudeDesktopAppCandidates() []string {
	switch claudeDesktopGOOS {
	case "darwin":
		return claudeDesktopDarwinAppCandidates()
	case "windows":
		return claudeDesktopWindowsAppCandidates()
	default:
		return nil
	}
}

func claudeDesktopDarwinAppCandidates() []string {
	candidates := []string{"/Applications/Claude.app"}
	if home, err := claudeDesktopUserHome(); err == nil {
		candidates = append(candidates, filepath.Join(home, "Applications", "Claude.app"))
	}
	return candidates
}

func claudeDesktopWindowsAppCandidates() []string {
	local, err := claudeDesktopLocalAppData()
	if err != nil {
		return nil
	}

	candidates := []string{
		filepath.Join(local, "Programs", "Claude", "Claude.exe"),
		filepath.Join(local, "Programs", "Claude Desktop", "Claude.exe"),
		filepath.Join(local, "Claude", "Claude.exe"),
		filepath.Join(local, "Claude Nest", "Claude.exe"),
		filepath.Join(local, "Claude Desktop", "Claude.exe"),
		filepath.Join(local, "AnthropicClaude", "Claude.exe"),
	}
	for _, pattern := range []string{
		filepath.Join(local, "AnthropicClaude", "app-*", "Claude.exe"),
		filepath.Join(local, "Programs", "Claude", "app-*", "Claude.exe"),
		filepath.Join(local, "Programs", "Claude Desktop", "app-*", "Claude.exe"),
	} {
		matches, _ := claudeDesktopGlob(pattern)
		candidates = append(candidates, matches...)
	}
	return claudeDesktopDedupePaths(candidates)
}

func claudeDesktopDedupePaths(paths []string) []string {
	out := make([]string, 0, len(paths))
	seen := make(map[string]bool, len(paths))
	for _, path := range paths {
		if strings.TrimSpace(path) == "" {
			continue
		}
		key := strings.ToLower(path)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, path)
	}
	return out
}

type claudeDesktopPaths struct {
	normalConfig  string
	desktopConfig string
	meta          string
	profile       string
}

type claudeDesktopThirdPartyPaths struct {
	desktopConfig string
	meta          string
	profile       string
}

type claudeDesktopTargets struct {
	normalConfigs      []string
	thirdPartyProfiles []claudeDesktopThirdPartyPaths
}

func claudeDesktopConfigPaths() (claudeDesktopPaths, error) {
	switch claudeDesktopGOOS {
	case "darwin":
		return claudeDesktopDarwinConfigPaths()
	case "windows":
		return claudeDesktopWindowsConfigPaths()
	default:
		return claudeDesktopPaths{}, claudeDesktopSupported()
	}
}

func claudeDesktopDarwinConfigPaths() (claudeDesktopPaths, error) {
	normalRoots, thirdPartyRoots, err := claudeDesktopDarwinProfileRoots()
	if err != nil {
		return claudeDesktopPaths{}, err
	}
	normalBase := normalRoots[0]
	thirdPartyBase := thirdPartyRoots[0]
	return claudeDesktopPaths{
		normalConfig:  filepath.Join(normalBase, "claude_desktop_config.json"),
		desktopConfig: filepath.Join(thirdPartyBase, "claude_desktop_config.json"),
		meta:          filepath.Join(thirdPartyBase, "configLibrary", "_meta.json"),
		profile:       filepath.Join(thirdPartyBase, "configLibrary", claudeDesktopProfileID+".json"),
	}, nil
}

func claudeDesktopWindowsConfigPaths() (claudeDesktopPaths, error) {
	normalBase, err := claudeDesktopProfileDir(true)
	if err != nil {
		return claudeDesktopPaths{}, err
	}
	thirdPartyBase, err := claudeDesktopProfileDir(false)
	if err != nil {
		return claudeDesktopPaths{}, err
	}
	return claudeDesktopPaths{
		normalConfig:  filepath.Join(normalBase, "claude_desktop_config.json"),
		desktopConfig: filepath.Join(thirdPartyBase, "claude_desktop_config.json"),
		meta:          filepath.Join(thirdPartyBase, "configLibrary", "_meta.json"),
		profile:       filepath.Join(thirdPartyBase, "configLibrary", claudeDesktopProfileID+".json"),
	}, nil
}

func claudeDesktopProfileDir(normal bool) (string, error) {
	candidates := claudeDesktopProfileDirCandidates(normal)
	if len(candidates) == 0 {
		return "", errors.New("Claude Desktop profile directory could not be resolved")
	}
	for _, candidate := range candidates {
		if _, err := claudeDesktopStat(candidate); err == nil {
			return candidate, nil
		}
	}
	return candidates[0], nil
}

func claudeDesktopProfileDirCandidates(normal bool) []string {
	if claudeDesktopGOOS != "windows" {
		return nil
	}
	normalRoots, thirdPartyRoots, err := claudeDesktopWindowsProfileRoots()
	if err != nil {
		return nil
	}
	if normal {
		return normalRoots
	}
	return thirdPartyRoots
}

func claudeDesktopDarwinProfileRoots() ([]string, []string, error) {
	home, err := claudeDesktopUserHome()
	if err != nil {
		return nil, nil, err
	}
	base := filepath.Join(home, "Library", "Application Support")
	return []string{filepath.Join(base, "Claude")}, []string{filepath.Join(base, "Claude-3p")}, nil
}

func claudeDesktopWindowsProfileRoots() ([]string, []string, error) {
	local, err := claudeDesktopLocalAppData()
	if err != nil {
		return nil, nil, err
	}
	normalRoots := []string{
		filepath.Join(local, "Claude"),
		filepath.Join(local, "Claude Nest"),
	}
	thirdPartyRoots := []string{
		filepath.Join(local, "Claude-3p"),
		filepath.Join(local, "Claude Nest-3p"),
	}
	return normalRoots, thirdPartyRoots, nil
}

func claudeDesktopTargetPaths() (claudeDesktopTargets, error) {
	var (
		normalRoots     []string
		thirdPartyRoots []string
		err             error
	)

	switch claudeDesktopGOOS {
	case "darwin":
		normalRoots, thirdPartyRoots, err = claudeDesktopDarwinProfileRoots()
	case "windows":
		normalRoots, thirdPartyRoots, err = claudeDesktopWindowsProfileRoots()
	default:
		err = claudeDesktopSupported()
	}
	if err != nil {
		return claudeDesktopTargets{}, err
	}

	return newClaudeDesktopTargets(normalRoots, thirdPartyRoots), nil
}

func newClaudeDesktopTargets(normalRoots, thirdPartyRoots []string) claudeDesktopTargets {
	targets := claudeDesktopTargets{}
	for _, root := range claudeDesktopDedupePaths(normalRoots) {
		targets.normalConfigs = append(targets.normalConfigs, filepath.Join(root, "claude_desktop_config.json"))
	}
	for _, root := range claudeDesktopDedupePaths(thirdPartyRoots) {
		targets.thirdPartyProfiles = append(targets.thirdPartyProfiles, claudeDesktopThirdPartyPaths{
			desktopConfig: filepath.Join(root, "claude_desktop_config.json"),
			meta:          filepath.Join(root, "configLibrary", "_meta.json"),
			profile:       filepath.Join(root, "configLibrary", claudeDesktopProfileID+".json"),
		})
	}
	return targets
}

func claudeDesktopLocalAppData() (string, error) {
	if local := strings.TrimSpace(os.Getenv("LOCALAPPDATA")); local != "" {
		return local, nil
	}
	if home := strings.TrimSpace(os.Getenv("USERPROFILE")); home != "" {
		return filepath.Join(home, "AppData", "Local"), nil
	}
	home, err := claudeDesktopUserHome()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, "AppData", "Local"), nil
}

func writeClaudeDesktopDeploymentMode(path, mode string) error {
	cfg, err := readClaudeDesktopJSONAllowMissing(path)
	if err != nil {
		return fmt.Errorf("parse Claude Desktop config: %w", err)
	}
	cfg["deploymentMode"] = mode
	return writeClaudeDesktopJSON(path, cfg)
}

func writeClaudeDesktopMeta(path, id, name string) error {
	meta, err := readClaudeDesktopJSONAllowMissing(path)
	if err != nil {
		return fmt.Errorf("parse Claude Desktop config metadata: %w", err)
	}

	meta["appliedId"] = id
	entries := make([]any, 0)
	for _, entry := range claudeDesktopAnySlice(meta["entries"]) {
		entryMap, _ := entry.(map[string]any)
		if entryMap == nil {
			entries = append(entries, entry)
			continue
		}
		if entryID, _ := entryMap["id"].(string); entryID == id {
			continue
		}
		entries = append(entries, entryMap)
	}
	entries = append(entries, map[string]any{
		"id":   id,
		"name": name,
	})
	meta["entries"] = entries
	return writeClaudeDesktopJSON(path, meta)
}

func writeClaudeDesktopGatewayProfile(path, baseURL, apiKey string, forceChooser, autoMode bool, models []claudeDesktopModel) error {
	cfg, err := readClaudeDesktopJSONAllowMissing(path)
	if err != nil {
		return fmt.Errorf("parse Claude Desktop Ollama profile: %w", err)
	}
	cfg["inferenceProvider"] = "gateway"
	cfg["inferenceGatewayBaseUrl"] = baseURL
	cfg["inferenceGatewayApiKey"] = apiKey
	cfg["inferenceGatewayAuthScheme"] = "bearer"
	cfg["deploymentDisplayName"] = claudeDesktopProfileName
	cfg["chatTabEnabled"] = true
	if len(models) > 0 {
		cfg["inferenceModels"] = models
		cfg["inferenceCustomHeaders"] = map[string]string{"X-Ollama-Models": claudeDesktopModelHeader(models)}
	} else {
		delete(cfg, "inferenceModels")
	}
	cfg["disableDeploymentModeChooser"] = forceChooser
	cfg["coworkEgressAllowedHosts"] = claudeDesktopEgressHosts
	cfg["disableEssentialTelemetry"] = true
	cfg["disableNonessentialTelemetry"] = true
	cfg["autoModeEnabled"] = autoMode
	return writeClaudeDesktopJSON(path, cfg)
}

func restoreClaudeDesktopMeta(path string) error {
	meta, err := readClaudeDesktopJSONAllowMissing(path)
	if err != nil {
		return fmt.Errorf("parse Claude Desktop config metadata: %w", err)
	}
	if len(meta) == 0 {
		return nil
	}

	changed := false
	if appliedID, _ := meta["appliedId"].(string); appliedID == claudeDesktopProfileID {
		delete(meta, "appliedId")
		changed = true
	}

	entries := claudeDesktopAnySlice(meta["entries"])
	if entries != nil {
		filtered := make([]any, 0, len(entries))
		for _, entry := range entries {
			entryMap, _ := entry.(map[string]any)
			if entryID, _ := entryMap["id"].(string); entryID == claudeDesktopProfileID {
				changed = true
				continue
			}
			filtered = append(filtered, entry)
		}
		meta["entries"] = filtered
	}

	if !changed {
		return nil
	}
	return writeClaudeDesktopJSON(path, meta)
}

func restoreClaudeDesktopOllamaProfile(path string) error {
	cfg, err := readClaudeDesktopJSONAllowMissing(path)
	if err != nil {
		return fmt.Errorf("parse Claude Desktop Ollama profile: %w", err)
	}
	if len(cfg) == 0 {
		return nil
	}
	cfg["disableDeploymentModeChooser"] = false
	delete(cfg, "inferenceProvider")
	delete(cfg, "inferenceGatewayBaseUrl")
	delete(cfg, "inferenceGatewayAuthScheme")
	delete(cfg, "deploymentDisplayName")
	delete(cfg, "inferenceModels")
	delete(cfg, "inferenceCustomHeaders")
	delete(cfg, "coworkEgressAllowedHosts")
	delete(cfg, "autoModeEnabled")
	delete(cfg, "disableEssentialTelemetry")
	delete(cfg, "disableNonessentialTelemetry")
	return writeClaudeDesktopJSON(path, cfg)
}

func readClaudeDesktopAppliedID(path string) string {
	meta, err := readClaudeDesktopJSON(path)
	if err != nil {
		return ""
	}
	applied, _ := meta["appliedId"].(string)
	return applied
}

func readClaudeDesktopDeploymentMode(path string) string {
	cfg, err := readClaudeDesktopJSON(path)
	if err != nil {
		return ""
	}
	mode, _ := cfg["deploymentMode"].(string)
	return mode
}

func legacyClaudeDesktopProfile() (string, map[string]any) {
	if claudeDesktopGOOS != "darwin" || !claudeDesktopLocalServer(envconfig.ConnectableHost()) {
		return "", nil
	}
	paths, err := claudeDesktopConfigPaths()
	if err != nil || readClaudeDesktopDeploymentMode(paths.normalConfig) != "3p" ||
		readClaudeDesktopDeploymentMode(paths.desktopConfig) != "3p" ||
		readClaudeDesktopAppliedID(paths.meta) != claudeDesktopProfileID {
		return "", nil
	}
	cfg, err := readClaudeDesktopJSON(paths.profile)
	if err != nil || cfg["inferenceProvider"] != "gateway" {
		return "", nil
	}
	addr, _ := cfg["inferenceGatewayBaseUrl"].(string)
	if !claudeDesktopGatewayURLMatches(addr, claudeDesktopAppAddr) {
		return "", nil
	}
	// A direct server can also be configured on 11435. Only the new
	// profiles send the model mapping themselves.
	headers, _ := cfg["inferenceCustomHeaders"].(map[string]any)
	if _, ok := headers["X-Ollama-Models"]; ok {
		return "", nil
	}
	return paths.profile, cfg
}

func claudeDesktopGatewayURLMatches(value, addr string) bool {
	parsed, err := url.Parse(strings.TrimSpace(value))
	if err != nil || parsed.User != nil || parsed.RawQuery != "" || parsed.Fragment != "" {
		return false
	}
	if strings.TrimRight(parsed.EscapedPath(), "/") != "" {
		return false
	}
	return strings.EqualFold(parsed.Scheme, "http") && strings.EqualFold(parsed.Host, addr)
}

func readClaudeDesktopJSONAllowMissing(path string) (map[string]any, error) {
	cfg, err := readClaudeDesktopJSON(path)
	if errors.Is(err, os.ErrNotExist) {
		return map[string]any{}, nil
	}
	return cfg, err
}

func readClaudeDesktopJSON(path string) (map[string]any, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var cfg map[string]any
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, err
	}
	if cfg == nil {
		cfg = map[string]any{}
	}
	return cfg, nil
}

func writeClaudeDesktopJSON(path string, cfg any) error {
	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return fileutil.WriteWithBackup(path, data)
}

func claudeDesktopAnySlice(value any) []any {
	switch v := value.(type) {
	case []any:
		return v
	case nil:
		return nil
	default:
		return nil
	}
}

func claudeDesktopLaunchOrRestart(prompt string, reapplyProfile func() error) error {
	running, err := claudeDesktopIsRunning(context.Background())
	if err != nil {
		return fmt.Errorf("check whether Claude Desktop is running: %w", err)
	}
	if !running {
		return claudeDesktopOpenApp()
	}
	restart, err := ConfirmPrompt(prompt)
	if err != nil {
		return err
	}
	if !restart {
		fmt.Fprintln(os.Stderr, "\nQuit and reopen Claude Desktop when you're ready for the profile change to take effect.")
		return nil
	}
	return restartClaudeDesktop(reapplyProfile)
}

func restartClaudeDesktop(reapplyProfile func() error) error {
	restartAppPath := ""
	if claudeDesktopGOOS == "windows" {
		restartAppPath = claudeDesktopRunningAppPath()
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if err := claudeDesktopQuitApp(ctx); err != nil {
		return fmt.Errorf("quit Claude Desktop: %w", err)
	}
	if err := waitForClaudeDesktopExit(ctx); err != nil {
		return err
	}
	// Claude persists settings while shutting down. Reapply the profile after
	// exit so its last write cannot restore stale surface or gateway values.
	if err := reapplyProfile(); err != nil {
		reapplyErr := fmt.Errorf("reapply Claude Desktop profile: %w", err)
		if openErr := openClaudeDesktopAfterRestart(restartAppPath); openErr != nil {
			return errors.Join(reapplyErr, fmt.Errorf("reopen Claude Desktop after profile failure: %w", openErr))
		}
		return reapplyErr
	}
	return openClaudeDesktopAfterRestart(restartAppPath)
}

func openClaudeDesktopAfterRestart(restartAppPath string) error {
	if restartAppPath != "" {
		return claudeDesktopOpenAppPath(restartAppPath)
	}
	return claudeDesktopOpenApp()
}

func waitForClaudeDesktopExit(ctx context.Context) error {
	for {
		running, err := claudeDesktopIsRunning(ctx)
		// Time can also run out during the check. Report that as not quitting.
		if err != nil && ctx.Err() == nil {
			return fmt.Errorf("check whether Claude Desktop is running: %w", err)
		}
		if err == nil && !running {
			return nil
		}
		select {
		case <-ctx.Done():
			return errors.New("Claude Desktop did not quit; quit it manually and re-run the command")
		case <-time.After(200 * time.Millisecond):
		}
	}
}

func defaultClaudeDesktopRunning(ctx context.Context) (bool, error) {
	var (
		out []byte
		err error
	)
	switch claudeDesktopGOOS {
	case "darwin":
		out, err = claudeDesktopAppleScript(ctx, "return (apps's |count|()) > 0")
		if err == nil {
			return strconv.ParseBool(strings.TrimSpace(string(out)))
		}
	case "windows":
		out, err = powerShell(ctx, `(Get-Process claude -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowHandle -ne 0 } | Select-Object -First 1).Id`).Output()
	default:
		return false, nil
	}
	if ctxErr := ctx.Err(); ctxErr != nil {
		return false, ctxErr
	}
	if err != nil {
		return false, err
	}
	return strings.TrimSpace(string(out)) != "", nil
}

func defaultClaudeDesktopOpenApp() error {
	switch claudeDesktopGOOS {
	case "windows":
		if path := claudeDesktopAppPath(); path != "" {
			return claudeDesktopOpenAppPath(path)
		}
		if path := claudeDesktopRunningAppPath(); path != "" {
			return claudeDesktopOpenAppPath(path)
		}
		return errors.New("Claude Desktop executable was not found; open Claude Desktop manually once and re-run 'ollama launch claude-desktop --restore'")
	case "darwin":
		path := claudeDesktopAppPath()
		if path == "" {
			return errors.New("Claude Desktop app was not found")
		}
		return openClaudeDesktopDarwin(path)
	default:
		return claudeDesktopSupported()
	}
}

func defaultClaudeDesktopOpenAppPath(path string) error {
	switch claudeDesktopGOOS {
	case "windows":
		return powerShell(context.Background(), "Start-Process -FilePath "+quotePowerShellString(path)).Run()
	case "darwin":
		return openClaudeDesktopDarwin(path)
	default:
		return claudeDesktopSupported()
	}
}

func claudeDesktopDarwinOpenArgs(path string) []string {
	return []string{path}
}

func openClaudeDesktopDarwin(path string) error {
	cmd := exec.Command("/usr/bin/open", claudeDesktopDarwinOpenArgs(path)...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func defaultClaudeDesktopRunningAppPath() string {
	if claudeDesktopGOOS != "windows" {
		return ""
	}
	script := `(Get-Process claude -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowHandle -ne 0 -and $_.Path } | Select-Object -First 1 -ExpandProperty Path)`
	out, err := powerShell(context.Background(), script).Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func defaultClaudeDesktopQuitApp(ctx context.Context) error {
	if claudeDesktopGOOS == "windows" {
		script := `Get-Process claude -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowHandle -ne 0 } | ForEach-Object { [void]$_.CloseMainWindow() }`
		return powerShell(ctx, script).Run()
	}
	// Telling Claude to quit would need permission to automate it, which may be denied.
	_, err := claudeDesktopAppleScript(ctx, `repeat with claude in apps
	claude's terminate()
end repeat`)
	return err
}

// claudeDesktopAppleScript runs script with apps set to the running copies of Claude
// Desktop. Matching command lines instead would also find processes that only mention it.
func claudeDesktopAppleScript(ctx context.Context, script string) ([]byte, error) {
	out, err := exec.CommandContext(ctx, "osascript", "-e", `use framework "AppKit"
set apps to current application's NSRunningApplication's runningApplicationsWithBundleIdentifier:"`+claudeDesktopBundleID+`"
`+script).Output()
	if exitErr := (*exec.ExitError)(nil); errors.As(err, &exitErr) && len(exitErr.Stderr) > 0 {
		return nil, fmt.Errorf("%w: %s", err, strings.TrimSpace(string(exitErr.Stderr)))
	}
	return out, err
}

func powerShell(ctx context.Context, script string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, "powershell.exe", "-NoProfile", "-Command", script)
	hideWindow(cmd)
	return cmd
}

func quotePowerShellString(s string) string {
	return "'" + strings.ReplaceAll(s, "'", "''") + "'"
}
