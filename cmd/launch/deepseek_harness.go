package launch

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"

	"github.com/ollama/ollama/cmd/config"
	"github.com/ollama/ollama/cmd/internal/fileutil"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/types/model"
	"gopkg.in/yaml.v3"
)

const (
	deepSeekHarnessIntegrationName = "dsh"
	deepSeekHarnessNpmPackage      = "@deepseek-ai/dsh@latest"
	deepSeekHarnessProvider        = "ollama"
	deepSeekHarnessAPIKeyEnv       = "OLLAMA_LAUNCH_DSH_API_KEY"
	deepSeekHarnessWebSettings     = "web-search-deepseek"

	deepSeekHarnessCompactionHeadroom   = 65_536
	deepSeekHarnessMaxTokensContextFrac = 8
)

// deepSeekHarnessMaxTokens bounds the maxTokens dsh is told about so that its
// automatic context compaction keeps working. dsh (0.2.x) reserves maxTokens
// plus a 64k headroom out of the context window before it will compact, and
// disables compaction entirely when that reservation reaches the window. Our
// cloud limits often report an output limit equal to the full context window,
// which would leave dsh running without compaction until the context is simply
// full. The compaction threshold is also the window minus that reservation, so
// a large maxTokens makes compaction fire early: half of a 262k window as
// maxTokens would compact at 64k. Capping maxTokens to an eighth of the window
// keeps compaction at roughly seven eighths, and when even that leaves under
// two headrooms of room the value is omitted so dsh falls back to its default.
func deepSeekHarnessMaxTokens(contextLength, maxOutputTokens int) int {
	if maxOutputTokens <= 0 {
		return 0
	}
	if contextLength <= 0 {
		return maxOutputTokens
	}
	maxTokens := min(maxOutputTokens, contextLength/deepSeekHarnessMaxTokensContextFrac)
	if contextLength-maxTokens < 2*deepSeekHarnessCompactionHeadroom {
		return 0
	}
	return maxTokens
}

var (
	deepSeekHarnessLookPath = exec.LookPath
	deepSeekHarnessCommand  = exec.Command
	deepSeekHarnessGOOS     = runtime.GOOS
)

// DeepSeekHarness is the Ollama-managed DeepSeek Harness integration.
// It passes an Ollama-owned Cordis patch file via --patch for this invocation.
// The user's normal DSH_HOME, profiles, sessions, credentials, and other patch
// layers remain available and untouched.
type DeepSeekHarness struct{}

func (d *DeepSeekHarness) String() string { return "DeepSeek Harness" }

func (d *DeepSeekHarness) Run(_ string, _ []LaunchModel, args []string) error {
	if err := validateDeepSeekHarnessArgs(args); err != nil {
		return err
	}

	patchPath, err := deepSeekHarnessPatchPath()
	if err != nil {
		return err
	}

	cmd, err := deepSeekHarnessLaunchCommand(deepSeekHarnessLaunchArgs(patchPath, args))
	if err != nil {
		return err
	}
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Env = deepSeekHarnessLaunchEnv(os.Environ())
	return cmd.Run()
}

func deepSeekHarnessLaunchArgs(patchPath string, args []string) []string {
	launchArgs := []string{"web", "--patch", patchPath}
	return append(launchArgs, args...)
}

func validateDeepSeekHarnessArgs(args []string) error {
	for _, arg := range args {
		if arg == "--patch" || strings.HasPrefix(arg, "--patch=") {
			return fmt.Errorf("conflicting extra argument %q: ollama launch dsh manages --patch", arg)
		}
	}
	return nil
}

func deepSeekHarnessLaunchEnv(env []string) []string {
	return deepSeekHarnessUpsertEnv(env, deepSeekHarnessAPIKeyEnv, "ollama")
}

func deepSeekHarnessUpsertEnv(env []string, key, value string) []string {
	prefix := key + "="
	out := make([]string, 0, len(env)+1)
	for _, entry := range env {
		if strings.HasPrefix(entry, prefix) {
			continue
		}
		out = append(out, entry)
	}
	return append(out, prefix+value)
}

func ensureDeepSeekHarnessInstalled() (string, error) {
	if path, err := deepSeekHarnessLookPath("dsh"); err == nil {
		return path, nil
	}
	npm, err := deepSeekHarnessLookPath("npm")
	if err != nil {
		return "", fmt.Errorf("dsh is not installed and npm (Node.js) is required\n\nInstall Node.js first:\n  https://nodejs.org/\n\nThen re-run:\n  ollama launch dsh")
	}

	ok, err := ConfirmPrompt("DeepSeek Harness is not installed. Install with npm?")
	if err != nil {
		return "", err
	}
	if !ok {
		return "", fmt.Errorf("deepseek harness installation cancelled")
	}

	fmt.Fprintln(os.Stderr, "\nInstalling DeepSeek Harness...")
	cmd, err := deepSeekHarnessNpmCommand(npm, []string{"install", "-g", deepSeekHarnessNpmPackage})
	if err != nil {
		return "", err
	}
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		if _, npxErr := deepSeekHarnessLookPath("npx"); npxErr != nil {
			return "", fmt.Errorf("failed to install deepseek harness: %w", err)
		}
		return "", nil
	}

	path, err := deepSeekHarnessLookPath("dsh")
	if err != nil {
		return "", fmt.Errorf("deepseek harness was installed but dsh was not found on PATH\n\nYou may need to restart your shell")
	}
	fmt.Fprintf(os.Stderr, "%sDeepSeek Harness installed successfully%s\n\n", ansiGreen, ansiReset)
	return path, nil
}

func deepSeekHarnessExecutableCommand(bin string, args []string) (*exec.Cmd, error) {
	return deepSeekHarnessNodeShimCommand(bin, []string{"node_modules", "@deepseek-ai", "dsh", "lib", "bin.js"}, args)
}

func deepSeekHarnessNpmCommand(bin string, args []string) (*exec.Cmd, error) {
	return deepSeekHarnessNodeShimCommand(bin, []string{"node_modules", "npm", "bin", "npm-cli.js"}, args)
}

func deepSeekHarnessLaunchCommand(args []string) (*exec.Cmd, error) {
	bin, dshErr := deepSeekHarnessLookPath("dsh")
	if dshErr == nil {
		return deepSeekHarnessExecutableCommand(bin, args)
	}

	npx, err := deepSeekHarnessLookPath("npx")
	if err != nil {
		return nil, fmt.Errorf("dsh is not installed: %w", dshErr)
	}
	return deepSeekHarnessNodeShimCommand(npx,
		[]string{"node_modules", "npm", "bin", "npx-cli.js"},
		append([]string{"--yes", deepSeekHarnessNpmPackage}, args...))
}

// Windows npm binaries are .cmd shims, which cannot be passed safely to
// CreateProcess with an argv. Invoke their JavaScript entrypoints with Node so
// passthrough arguments remain data rather than cmd.exe syntax.
func deepSeekHarnessNodeShimCommand(shim string, entrypointParts, args []string) (*exec.Cmd, error) {
	if deepSeekHarnessGOOS != "windows" || !deepSeekHarnessIsCommandShim(shim) {
		return deepSeekHarnessCommand(shim, args...), nil
	}

	node, err := deepSeekHarnessLookPath("node")
	if err != nil {
		return nil, fmt.Errorf("node is required to run %s on Windows: %w", filepath.Base(shim), err)
	}
	entrypoint := filepath.Join(append([]string{filepath.Dir(shim)}, entrypointParts...)...)
	if _, err := os.Stat(entrypoint); err != nil {
		return nil, fmt.Errorf("resolve Windows entrypoint for %s: %w", filepath.Base(shim), err)
	}
	return deepSeekHarnessCommand(node, append([]string{entrypoint}, args...)...), nil
}

func deepSeekHarnessIsCommandShim(path string) bool {
	ext := strings.ToLower(filepath.Ext(path))
	return ext == ".cmd" || ext == ".bat"
}

func (d *DeepSeekHarness) Paths() []string {
	patchPath, err := deepSeekHarnessPatchPath()
	if err != nil {
		return nil
	}
	return []string{patchPath}
}

func (d *DeepSeekHarness) Configure(modelName string) error {
	return d.ConfigureWithModels(modelName, []LaunchModel{fallbackLaunchModel(modelName)})
}

func (d *DeepSeekHarness) ConfigureWithModels(primary string, models []LaunchModel) error {
	if strings.TrimSpace(primary) == "" {
		return nil
	}
	if len(models) == 0 {
		models = []LaunchModel{fallbackLaunchModel(primary)}
	}
	if selected, ok := findLaunchModel(models, primary); ok {
		primary = selected.Name
	}

	patchPath, err := deepSeekHarnessPatchPath()
	if err != nil {
		return err
	}
	patchDoc, err := readDeepSeekHarnessPatchDocument(patchPath)
	if err != nil {
		return fmt.Errorf("parse deepseek harness launch patch: %w", err)
	}
	legacySettingsPath, err := deepSeekHarnessSettingsPath()
	if err != nil {
		return err
	}
	if err := applyDeepSeekHarnessPatch(patchDoc, primary, models, shouldManageOllamaWebSearch(), legacySettingsPath); err != nil {
		return err
	}

	patchData, err := yaml.Marshal(patchDoc)
	if err != nil {
		return err
	}
	return writeDeepSeekHarnessFile(patchPath, patchData)
}

func readDeepSeekHarnessPatch(path string) ([]map[string]any, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var patches []map[string]any
	if err := yaml.Unmarshal(data, &patches); err != nil {
		return nil, err
	}
	return patches, nil
}

func readDeepSeekHarnessPatchDocument(path string) (*yaml.Node, error) {
	document := &yaml.Node{Kind: yaml.DocumentNode}
	data, err := os.ReadFile(path)
	if err != nil {
		if !os.IsNotExist(err) {
			return nil, err
		}
		document.Content = []*yaml.Node{{Kind: yaml.SequenceNode, Tag: "!!seq"}}
		return document, nil
	}
	if err := yaml.Unmarshal(data, document); err != nil {
		return nil, err
	}
	if len(document.Content) == 0 || document.Content[0].Kind == yaml.ScalarNode && document.Content[0].Tag == "!!null" {
		document.Content = []*yaml.Node{{Kind: yaml.SequenceNode, Tag: "!!seq"}}
	}
	if document.Content[0].Kind != yaml.SequenceNode {
		return nil, fmt.Errorf("patch root must be a sequence")
	}
	return document, nil
}

type deepSeekHarnessYAMLField struct {
	key   string
	value any
}

func applyDeepSeekHarnessPatch(document *yaml.Node, primary string, models []LaunchModel, manageWebSearch bool, legacySettingsPath string) error {
	seq := document.Content[0]
	deepSeekHarnessRemoveLegacySettingsEntry(seq, legacySettingsPath)

	selected := deepSeekHarnessEnsurePatchConfig(seq, "agent-default-model")
	if err := deepSeekHarnessSetYAMLFields(selected, []deepSeekHarnessYAMLField{
		{"provider", deepSeekHarnessProvider},
		{"model", primary},
	}); err != nil {
		return err
	}

	llm := deepSeekHarnessEnsurePatchConfig(seq, "llm-pi-ai")
	providers := deepSeekHarnessEnsureYAMLMapping(llm, "providers")
	provider := deepSeekHarnessEnsureYAMLMapping(providers, deepSeekHarnessProvider)
	if err := deepSeekHarnessSetYAMLFields(provider, []deepSeekHarnessYAMLField{
		{"displayName", "Ollama"},
		{"apiKeyEnv", deepSeekHarnessAPIKeyEnv},
		{"api", "openai-completions"},
		{"baseURL", deepSeekHarnessBaseURL()},
		{"models", deepSeekHarnessModelConfigs(primary, models)},
	}); err != nil {
		return err
	}

	if !manageWebSearch {
		return nil
	}

	// Harness's bundled search provider appends /messages to this /v1 base and
	// sends the Anthropic web_search server tool. This is separate from the main
	// model provider above; Harness does not expose a configured way to send the
	// native OpenAI Responses web_search tool.
	web := deepSeekHarnessEnsurePatchConfig(seq, deepSeekHarnessWebSettings)
	return deepSeekHarnessSetYAMLFields(web, []deepSeekHarnessYAMLField{
		{"apiKeyEnv", deepSeekHarnessAPIKeyEnv},
		{"baseURL", deepSeekHarnessBaseURL()},
		{"model", primary},
	})
}

func deepSeekHarnessSetYAMLFields(mapping *yaml.Node, fields []deepSeekHarnessYAMLField) error {
	for _, field := range fields {
		if err := deepSeekHarnessSetYAMLValue(mapping, field.key, field.value); err != nil {
			return err
		}
	}
	return nil
}

// deepSeekHarnessRemoveLegacySettingsEntry strips the obsolete `- id: settings`
// patch entry that earlier Ollama releases wrote for @deepseek-ai/dsh-settings-file.
func deepSeekHarnessRemoveLegacySettingsEntry(seq *yaml.Node, legacySettingsPath string) {
	if legacySettingsPath == "" {
		return
	}
	filtered := seq.Content[:0]
	for _, entry := range seq.Content {
		if deepSeekHarnessIsLegacySettingsEntry(entry, legacySettingsPath) {
			continue
		}
		filtered = append(filtered, entry)
	}
	seq.Content = filtered
}

func deepSeekHarnessIsLegacySettingsEntry(entry *yaml.Node, legacySettingsPath string) bool {
	if entry == nil || entry.Kind != yaml.MappingNode || len(entry.Content) != 4 {
		return false
	}
	idNode := deepSeekHarnessYAMLValue(entry, "id")
	if idNode == nil || idNode.Kind != yaml.ScalarNode || idNode.Value != "settings" {
		return false
	}
	cfgNode := deepSeekHarnessYAMLValue(entry, "config")
	if cfgNode == nil || cfgNode.Kind != yaml.MappingNode || len(cfgNode.Content) != 2 {
		return false
	}
	pathNode := deepSeekHarnessYAMLValue(cfgNode, "path")
	return pathNode != nil && pathNode.Kind == yaml.ScalarNode && pathNode.Value == legacySettingsPath
}

func deepSeekHarnessEnsurePatchConfig(seq *yaml.Node, id string) *yaml.Node {
	for i := len(seq.Content) - 1; i >= 0; i-- {
		entry := seq.Content[i]
		if entry == nil || entry.Kind != yaml.MappingNode || deepSeekHarnessYAMLValue(entry, "insert") != nil {
			continue
		}
		idNode := deepSeekHarnessYAMLValue(entry, "id")
		if idNode != nil && idNode.Kind == yaml.ScalarNode && idNode.Value == id {
			return deepSeekHarnessEnsureYAMLMapping(entry, "config")
		}
	}
	configNode := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
	entry := &yaml.Node{
		Kind: yaml.MappingNode,
		Tag:  "!!map",
		Content: []*yaml.Node{
			{Kind: yaml.ScalarNode, Tag: "!!str", Value: "id"},
			{Kind: yaml.ScalarNode, Tag: "!!str", Value: id},
			{Kind: yaml.ScalarNode, Tag: "!!str", Value: "config"},
			configNode,
		},
	}
	seq.Content = append(seq.Content, entry)
	return configNode
}

func deepSeekHarnessEnsureYAMLMapping(mapping *yaml.Node, key string) *yaml.Node {
	if value := deepSeekHarnessYAMLValue(mapping, key); value != nil && value.Kind == yaml.MappingNode {
		return value
	}
	value := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
	deepSeekHarnessSetYAMLNode(mapping, key, value)
	return value
}

func deepSeekHarnessSetYAMLValue(mapping *yaml.Node, key string, value any) error {
	node := &yaml.Node{}
	if err := node.Encode(value); err != nil {
		return err
	}
	deepSeekHarnessSetYAMLNode(mapping, key, node)
	return nil
}

func deepSeekHarnessSetYAMLNode(mapping *yaml.Node, key string, value *yaml.Node) {
	for i := 0; i+1 < len(mapping.Content); i += 2 {
		if mapping.Content[i].Value == key {
			mapping.Content[i+1] = value
			return
		}
	}
	mapping.Content = append(mapping.Content,
		&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: key},
		value,
	)
}

func deepSeekHarnessYAMLValue(mapping *yaml.Node, key string) *yaml.Node {
	for i := 0; i+1 < len(mapping.Content); i += 2 {
		if mapping.Content[i].Value == key {
			return mapping.Content[i+1]
		}
	}
	return nil
}

func deepSeekHarnessModelConfigs(primary string, models []LaunchModel) []any {
	ordered := append([]LaunchModel(nil), models...)
	if selected, ok := findLaunchModel(ordered, primary); ok {
		ordered = append([]LaunchModel{selected}, removeLaunchModel(ordered, primary)...)
	} else {
		ordered = append([]LaunchModel{fallbackLaunchModel(primary)}, ordered...)
	}

	configs := make([]any, 0, len(ordered))
	seen := make(map[string]bool, len(ordered))
	for _, item := range ordered {
		if item.Name == "" || seen[item.Name] {
			continue
		}
		seen[item.Name] = true
		entry := map[string]any{
			"id":    item.Name,
			"name":  item.Name,
			"input": []string{"text"},
		}
		if slices.Contains(item.Capabilities, model.CapabilityVision) {
			entry["input"] = []string{"text", "image"}
		}
		if item.ContextLength > 0 {
			entry["contextWindow"] = item.ContextLength
		}
		if maxTokens := deepSeekHarnessMaxTokens(item.ContextLength, item.MaxOutputTokens); maxTokens > 0 {
			entry["maxTokens"] = maxTokens
		}
		configs = append(configs, entry)
	}
	return configs
}

func (d *DeepSeekHarness) CurrentModel() string {
	patchPath, err := deepSeekHarnessPatchPath()
	if err != nil {
		return ""
	}
	patches, err := readDeepSeekHarnessPatch(patchPath)
	if err != nil {
		return ""
	}

	selected, ok := deepSeekHarnessPatchConfig(patches, "agent-default-model")
	if !ok || selected["provider"] != deepSeekHarnessProvider {
		return ""
	}
	modelName, _ := selected["model"].(string)
	if modelName == "" {
		return ""
	}

	llm, ok := deepSeekHarnessPatchConfig(patches, "llm-pi-ai")
	if !ok {
		return ""
	}
	providers, _ := llm["providers"].(map[string]any)
	provider, _ := providers[deepSeekHarnessProvider].(map[string]any)
	if !deepSeekHarnessProviderHealthy(provider, modelName) {
		return ""
	}
	if !shouldManageOllamaWebSearch() {
		return modelName
	}
	web, ok := deepSeekHarnessPatchConfig(patches, deepSeekHarnessWebSettings)
	if !ok || !deepSeekHarnessWebProviderHealthy(web, modelName) {
		return ""
	}
	return modelName
}

func deepSeekHarnessPatchConfig(patches []map[string]any, id string) (map[string]any, bool) {
	for i := len(patches) - 1; i >= 0; i-- {
		entry := patches[i]
		if entry == nil {
			continue
		}
		if _, hasInsert := entry["insert"]; hasInsert {
			continue
		}
		if entry["id"] != id {
			continue
		}
		if disabled, _ := entry["disabled"].(bool); disabled {
			return nil, false
		}
		cfg, _ := entry["config"].(map[string]any)
		return cfg, cfg != nil
	}
	return nil, false
}

func deepSeekHarnessProviderHealthy(provider map[string]any, modelName string) bool {
	if provider == nil || provider["api"] != "openai-completions" || provider["apiKeyEnv"] != deepSeekHarnessAPIKeyEnv {
		return false
	}
	baseURL, _ := provider["baseURL"].(string)
	if strings.TrimRight(baseURL, "/") != strings.TrimRight(deepSeekHarnessBaseURL(), "/") {
		return false
	}
	models, _ := provider["models"].([]any)
	for _, raw := range models {
		entry, _ := raw.(map[string]any)
		if entry["id"] == modelName {
			return true
		}
	}
	return false
}

func deepSeekHarnessWebProviderHealthy(web map[string]any, modelName string) bool {
	if web == nil || web["apiKeyEnv"] != deepSeekHarnessAPIKeyEnv || web["model"] != modelName {
		return false
	}
	baseURL, _ := web["baseURL"].(string)
	return strings.TrimRight(baseURL, "/") == strings.TrimRight(deepSeekHarnessBaseURL(), "/")
}

func (d *DeepSeekHarness) Onboard() error {
	return config.MarkIntegrationOnboarded(deepSeekHarnessIntegrationName)
}

func (d *DeepSeekHarness) RequiresInteractiveOnboarding() bool { return false }

func deepSeekHarnessBaseURL() string {
	return strings.TrimRight(envconfig.ConnectableHost().String(), "/") + "/v1"
}

func deepSeekHarnessConfigDir() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".ollama", "launch", "dsh"), nil
}

func deepSeekHarnessSettingsPath() (string, error) {
	dir, err := deepSeekHarnessConfigDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, "settings.yaml"), nil
}

func deepSeekHarnessPatchPath() (string, error) {
	dir, err := deepSeekHarnessConfigDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, "ollama.cordis.yml"), nil
}

func writeDeepSeekHarnessFile(path string, data []byte) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	if err := os.Chmod(dir, 0o700); err != nil {
		return err
	}
	if err := fileutil.WriteWithBackup(path, data, deepSeekHarnessIntegrationName); err != nil {
		return err
	}
	return os.Chmod(path, 0o600)
}
