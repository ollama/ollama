package launch

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/types/model"
	"golang.org/x/mod/semver"
)

const (
	openCodeInstallScript = "curl -fsSL https://opencode.ai/v2/install | bash"
	openCodePluginID      = "ollama.integration"
	openCodePluginRepo    = "ollama/opencode-ollama"
	openCodePluginSource  = "git+https://github.com/" + openCodePluginRepo + ".git#main"
	openCodePrototypeRepo = "hoyyeva/opencode-ollama"
	openCodeStartupEnv    = "OLLAMA_OPENCODE_STARTUP"
	openCodeDefaultEnv    = "OLLAMA_OPENCODE_SELECT_DEFAULT"
	openCodeMinVersion    = "v2.4.1"
)

var openCodeGOOS = runtime.GOOS

var openCodePortInUse = regexp.MustCompile(`(?m)^Error: Managed service port [0-9]+ on 127\.0\.0\.1 is already in use\b`)

type OpenCode struct{}

type openCodeBinary struct {
	path, version string
}

func (b openCodeBinary) isV1() bool { return semver.Major(b.version) == "v1" }

func findVersionedOpenCode(ctx context.Context) openCodeBinary {
	path, ok := findOpenCode()
	if !ok {
		return openCodeBinary{}
	}
	return openCodeBinary{path: path, version: openCodeVersion(ctx, path)}
}

type openCodeStartup struct {
	Model            string `json:"model"`
	ModelWarning     string `json:"modelWarning,omitempty"`
	CheckModelAccess bool   `json:"checkModelAccess,omitempty"`
	AutoApprove      bool   `json:"autoApprove,omitempty"`
}

func (o *OpenCode) String() string { return "OpenCode" }

func (o *OpenCode) Run(model string, models []LaunchModel, args []string) error {
	ctx := context.Background()
	binary := findVersionedOpenCode(ctx)
	if binary.isV1() {
		return (&openCodeV1{binary: binary}).Run(model, models, args)
	}
	req := IntegrationLaunchRequest{ModelOverride: model, ExtraArgs: args}
	return o.launchV2(ctx, binary, req, launchIntegrationPolicy(req))
}

func (o *OpenCode) launchV2(ctx context.Context, binary openCodeBinary, req IntegrationLaunchRequest, policy LaunchPolicy) error {
	if req.ConfigureOnly && (req.ModelOverride != "" || len(req.ExtraArgs) > 0) {
		return errors.New("--config installs the OpenCode plugin. Use --model and extra arguments when launching OpenCode")
	}
	args := req.ExtraArgs
	runHelp, runWorktree := openCodeRunFlags(args)
	var startupEnv string
	var cloudRunModel string
	selectDefault := false
	if runHelp {
		args = []string{"run", "--help"}
	} else if req.ModelOverride != "" {
		startup, err := openCodeStartupModel(req.ModelOverride, policy.Confirm == LaunchConfirmAutoApprove)
		if err != nil {
			return err
		}
		switch {
		case len(args) == 0:
			data, err := json.Marshal(startup)
			if err != nil {
				return err
			}
			startupEnv = openCodeStartupEnv + "=" + string(data)
		case args[0] == "run":
			args = append([]string{"run", "--model", "ollama/" + startup.Model}, args[1:]...)
			if startup.CheckModelAccess {
				cloudRunModel = startup.Model
			}
		default:
			return errors.New("use --model to open a new OpenCode chat or with the OpenCode run command")
		}
	} else if len(args) == 0 && !req.ConfigureOnly {
		selectDefault = true
		startupEnv = openCodeDefaultEnv + "=1"
	}

	restoreConfirm := withLaunchConfirmPolicy(policy.confirmPolicy())
	defer restoreConfirm()
	if binary.path == "" {
		path, err := ensureOpenCodeInstalled()
		if err != nil {
			return err
		}
		binary = openCodeBinary{path: path, version: openCodeVersion(ctx, path)}
	}
	if semver.Major(binary.version) != "v2" || semver.Compare(binary.version, openCodeMinVersion) < 0 {
		detected := strings.TrimPrefix(binary.version, "v")
		if detected == "" {
			detected = "unknown"
		}
		return fmt.Errorf("ollama launch opencode requires OpenCode %s or newer in the 2.x series (found %s). Run `opencode upgrade` and try again", strings.TrimPrefix(openCodeMinVersion, "v"), detected)
	}
	if runHelp {
		cmd := exec.CommandContext(ctx, binary.path, args...)
		cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
		return cmd.Run()
	}
	if runWorktree && (cloudRunModel != "" || envconfig.Var("OLLAMA_HOST") != "") {
		return errors.New("cannot verify OLLAMA_HOST for OpenCode run --worktree because the new worktree can have its own Ollama provider settings. Run from the worktree directory without --worktree")
	}
	client := openCodeCommands{path: binary.path, connection: openCodeConnectionArgs(req.ExtraArgs)}
	defer client.closeTemporary()
	if err := ensureOpenCodePlugin(ctx, &client, openCodeDefaultServicePort(binary.version), cloudRunModel != ""); err != nil {
		return fmt.Errorf("prepare Ollama OpenCode plugin: %w", err)
	}
	if cloudRunModel != "" {
		if err := prepareOpenCodeCloudRun(ctx, &client, cloudRunModel); err != nil {
			return err
		}
	}
	if selectDefault {
		if session := preselectOpenCodeSession(ctx, &client); session != "" {
			args = []string{"--session", session}
		}
	}
	if !req.ConfigureOnly && isInteractiveSession() {
		fmt.Fprintln(os.Stderr, "Opening OpenCode...")
	}
	cmd := client.command(ctx, args...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	if startupEnv != "" {
		cmd.Env = append(cmd.Environ(), startupEnv)
	}
	if req.ConfigureOnly || startupEnv != "" {
		if err := runOpenCodeWithReadyCheck(ctx, cmd, req.ConfigureOnly); err != nil {
			return err
		}
		if req.ConfigureOnly {
			if client.temporary != nil {
				fmt.Fprintln(os.Stdout, "OpenCode is ready. Run ollama launch opencode while the default port is busy.")
			} else {
				fmt.Fprintln(os.Stdout, "OpenCode is ready. Run opencode to choose a model in /models.")
			}
		}
		return nil
	}
	return cmd.Run()
}

func openCodeRunFlags(args []string) (help, worktree bool) {
	// OpenCode also accepts global connection and logging flags before run.
	for len(args) > 0 && args[0] != "run" {
		flag, _, assigned := strings.Cut(args[0], "=")
		args = args[1:]
		switch flag {
		case "--server", "--log-level":
			if !assigned && len(args) > 0 {
				args = args[1:]
			}
		case "--standalone", "--print-logs":
		default:
			return false, false
		}
	}
	if len(args) == 0 || args[0] != "run" {
		return false, false
	}
	for _, arg := range args[1:] {
		if arg == "--" {
			break
		}
		flag, _, _ := strings.Cut(arg, "=")
		switch {
		case flag == "--help":
			help = true
		case flag == "--worktree":
			worktree = true
		case strings.HasPrefix(flag, "-") && !strings.HasPrefix(flag, "--"):
			// OpenCode groups short flags such as -cw and -wh.
			help = help || strings.ContainsRune(flag[1:], 'h')
			worktree = worktree || strings.ContainsRune(flag[1:], 'w')
		}
	}
	return help, worktree
}

// Use the same OpenCode service for the model readiness check as for run.
func openCodeConnectionArgs(args []string) []string {
	var connection []string
	for i := 0; i < len(args) && args[i] != "--"; i++ {
		arg := args[i]
		switch {
		case arg == "--server" && i+1 < len(args):
			connection = append(connection, arg, args[i+1])
			i++
		case arg == "--standalone" || strings.HasPrefix(arg, "--standalone=") || strings.HasPrefix(arg, "--server="):
			connection = append(connection, arg)
		}
	}
	return connection
}

func prepareOpenCodeCloudRun(ctx context.Context, oc *openCodeCommands, name string) error {
	client, err := api.ClientFromEnvironment()
	if err != nil {
		return err
	}
	installed, err := newModelInventory(client).Load(ctx)
	if err != nil {
		return fmt.Errorf("list installed Ollama models: %w", err)
	}
	if !hasLaunchModel(installed, name) {
		if err := pullMissingModel(ctx, client, name); err != nil {
			return err
		}
	}

	modelID := "ollama/" + name
	// A running server caches its model inventory. Open a private server when
	// that catalog is stale, leaving the shared service and its sessions alone.
	ready, cancel := context.WithTimeout(ctx, 40*time.Second)
	defer cancel()
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for first := true; ; first = false {
		output, err := oc.output(ready, "models")
		if ready.Err() == nil && err != nil {
			return fmt.Errorf("list OpenCode models: %w", err)
		}
		for line := range strings.SplitSeq(string(output), "\n") {
			if strings.TrimSpace(line) == modelID {
				return nil
			}
		}
		if first && ready.Err() == nil {
			if len(oc.connection) == 0 {
				if err := oc.startTemporary(ctx); err != nil {
					return err
				}
				config, err := readOpenCodeV2Config(ready, oc)
				if err != nil {
					return err
				}
				if err := checkOpenCodeOllamaHost(config); err != nil {
					return err
				}
				continue
			}
			fmt.Fprintf(os.Stderr, "Waiting for %s to appear in OpenCode...\n", name)
		}
		select {
		case <-ready.Done():
			if ctx.Err() != nil {
				return ctx.Err()
			}
			return fmt.Errorf("OpenCode did not discover %s. Check the Ollama provider in OpenCode and try again", modelID)
		case <-ticker.C:
		}
	}
}

func openCodeStartupModel(requested string, autoApprove bool) (openCodeStartup, error) {
	pullName, cloud, err := modelref.NormalizePullName(requested)
	if err != nil {
		return openCodeStartup{}, err
	}
	name := model.ParseName(pullName)
	if !name.IsValid() {
		return openCodeStartup{}, fmt.Errorf("invalid Ollama model name %q", requested)
	}
	return openCodeStartup{
		Model:            name.DisplayShortest(),
		ModelWarning:     deprecatedLaunchModelPrompt(requested, "OpenCode", "", "", ""),
		CheckModelAccess: cloud,
		AutoApprove:      autoApprove,
	}, nil
}

// findOpenCode returns the opencode binary path, checking PATH first then the
// curl installer location (~/.opencode/bin) which may not be on PATH yet.
func findOpenCode() (string, bool) {
	if p, err := exec.LookPath("opencode"); err == nil {
		return p, true
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", false
	}
	name := "opencode"
	if openCodeGOOS == "windows" {
		name = "opencode.exe"
	}
	fallback := filepath.Join(home, ".opencode", "bin", name)
	if _, err := os.Stat(fallback); err == nil {
		return fallback, true
	}
	return "", false
}

func openCodeVersion(ctx context.Context, path string) string {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	data, err := openCodeOutput(ctx, path, "--version")
	if err != nil {
		return ""
	}
	fields := strings.Fields(string(data))
	if len(fields) == 0 {
		return ""
	}
	version := "v" + strings.TrimPrefix(fields[len(fields)-1], "v")
	if semver.IsValid(version) {
		return version
	}
	return ""
}

func ensureOpenCodeInstalled() (string, error) {
	if opencodePath, ok := findOpenCode(); ok {
		return opencodePath, nil
	}

	if err := checkOpenCodeInstallerDependencies(); err != nil {
		return "", err
	}

	ok, err := ConfirmPrompt("OpenCode is not installed. Install now?")
	if err != nil {
		return "", err
	}
	if !ok {
		return "", fmt.Errorf("opencode installation cancelled")
	}

	bin, args, err := openCodeInstallerCommand(openCodeGOOS)
	if err != nil {
		return "", err
	}

	fmt.Fprintf(os.Stderr, "\nInstalling OpenCode...\n")
	cmd := exec.Command(bin, args...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("failed to install opencode: %w", err)
	}

	opencodePath, ok := findOpenCode()
	if !ok {
		return "", fmt.Errorf("opencode was installed but the binary was not found on PATH\n\nYou may need to restart your shell")
	}

	fmt.Fprintf(os.Stderr, "%sOpenCode installed successfully%s\n\n", ansiGreen, ansiReset)
	return opencodePath, nil
}

func checkOpenCodeInstallerDependencies() error {
	switch openCodeGOOS {
	case "windows":
		if _, err := exec.LookPath("npm"); err != nil {
			return fmt.Errorf("opencode is not installed and required dependencies are missing\n\nInstall the following first:\n  npm (Node.js): https://nodejs.org/\n\nThen re-run:\n  ollama launch opencode")
		}
	default:
		var missing []string
		if _, err := exec.LookPath("curl"); err != nil {
			missing = append(missing, "curl: https://curl.se/")
		}
		if _, err := exec.LookPath("bash"); err != nil {
			missing = append(missing, "bash: https://www.gnu.org/software/bash/")
		}
		if len(missing) > 0 {
			return fmt.Errorf("opencode is not installed and required dependencies are missing\n\nInstall the following first:\n  %s\n\nThen re-run:\n  ollama launch opencode", strings.Join(missing, "\n  "))
		}
	}
	return nil
}

func openCodeInstallerCommand(goos string) (string, []string, error) {
	switch goos {
	case "windows":
		return "npm", []string{"install", "-g", "@opencode/cli@2"}, nil
	case "darwin", "linux":
		return "bash", []string{"-c", "set -o pipefail; " + openCodeInstallScript}, nil
	default:
		return "", nil, fmt.Errorf("unsupported platform for opencode install: %s", goos)
	}
}

func ensureOpenCodePlugin(ctx context.Context, oc *openCodeCommands, defaultPort int, cloudRun bool) error {
	fmt.Fprintln(os.Stderr, "Checking OpenCode setup...")
	setup := oc
	if len(oc.connection) > 0 {
		// Plugin add and remove edit the local profile. Inspect that profile
		// even when the client was told to connect to a different server.
		setup = &openCodeCommands{path: oc.path}
		defer setup.closeTemporary()
	}
	output, err := listOpenCodePlugins(ctx, setup, defaultPort)
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if err != nil {
		var failure *exec.ExitError
		if errors.As(err, &failure) && len(failure.Stderr) > 0 {
			return fmt.Errorf("list OpenCode plugins: %w: %s", err, strings.TrimSpace(string(failure.Stderr)))
		}
		return fmt.Errorf("list OpenCode plugins: %w", err)
	}

	documents, err := readOpenCodeV2Config(ctx, setup)
	if err != nil {
		return err
	}
	if cloudRun || envconfig.Var("OLLAMA_HOST") != "" {
		providerConfig := documents
		if setup != oc {
			providerConfig, err = readOpenCodeV2Config(ctx, oc)
			if err != nil {
				return err
			}
		}
		if err := checkOpenCodeOllamaHost(providerConfig); err != nil {
			return err
		}
	}
	configured := configuredOpenCodeOllamaPlugins(documents)
	if len(configured) == 1 {
		return updateLegacyOpenCodePlugin(ctx, setup, output, configured[0] == openCodePluginSource)
	}
	if len(configured) > 1 {
		fmt.Fprintln(os.Stderr, "Removing duplicate Ollama plugin sources...")
		keep := configured[0]
		for _, source := range configured {
			if openCodePluginRepository(source) == openCodePluginRepo {
				keep = source
				break
			}
		}
		for _, source := range configured {
			if source == keep {
				continue
			}
			if _, err := openCodeOutput(ctx, oc.path, "plugin", "remove", source); err != nil {
				return fmt.Errorf("remove duplicate Ollama plugin: %w", err)
			}
		}
		if err := waitForOneOpenCodeOllamaPlugin(ctx, setup); err != nil {
			return err
		}
		return updateLegacyOpenCodePlugin(ctx, setup, output, keep == openCodePluginSource)
	}

	for line := range strings.SplitSeq(string(output), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 3 {
			continue
		}
		// OpenCode can list a resolved package before its plugin ID is registered.
		if fields[0] == openCodePluginID || (fields[0] == "-" && fields[1] != "-" && fields[2] == openCodePluginSource) {
			return updateLegacyOpenCodePlugin(ctx, setup, output, false)
		}
	}

	fmt.Fprintln(os.Stderr, "Installing the Ollama plugin...")
	cmd := exec.CommandContext(ctx, oc.path, "plugin", "add", openCodePluginSource)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	cmd.WaitDelay = time.Second
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("install %s: %w", openCodePluginSource, err)
	}
	return nil
}

func openCodeOfficialPluginRevision(output []byte) string {
	for _, line := range strings.Split(string(output), "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 3 && fields[2] == openCodePluginSource && fields[1] != "-" {
			return fields[1]
		}
	}
	return ""
}

func updateLegacyOpenCodePlugin(ctx context.Context, oc *openCodeCommands, output []byte, configured bool) error {
	revision := openCodeOfficialPluginRevision(output)
	if configured && revision == "" {
		// A managed service can list no plugins just before they finish loading.
		check, cancel := context.WithTimeout(ctx, 1500*time.Millisecond)
		defer cancel()
		ticker := time.NewTicker(100 * time.Millisecond)
		defer ticker.Stop()
		for revision == "" {
			select {
			case <-check.Done():
				return nil // The TUI still has to prove readiness before receiving input.
			case <-ticker.C:
				output, err := oc.output(check, "plugin", "list")
				if err != nil {
					return nil
				}
				revision = openCodeOfficialPluginRevision(output)
			}
		}
	}
	// OpenCode caches mutable Git sources until explicitly updated. These
	// published revisions of main predate the TUI readiness signal.
	switch revision {
	case "4012112", "bb50131", "07c3ea0":
		fmt.Fprintln(os.Stderr, "Updating the Ollama plugin...")
		cmd := oc.serviceCommand(ctx, "plugin", "update", openCodePluginSource)
		cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
		cmd.WaitDelay = time.Second
		if err := cmd.Run(); err != nil {
			return fmt.Errorf("update Ollama plugin: %w", err)
		}
	}
	return nil
}

func waitForOneOpenCodeOllamaPlugin(ctx context.Context, oc *openCodeCommands) error {
	refresh, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()
	for refresh.Err() == nil {
		documents, err := readOpenCodeV2Config(refresh, oc)
		if refresh.Err() != nil {
			break
		}
		if err != nil || len(configuredOpenCodeOllamaPlugins(documents)) == 1 {
			return err
		}
		select {
		case <-refresh.Done():
		case <-ticker.C:
		}
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return errors.New("OpenCode did not settle on one Ollama plugin source. Check your project OpenCode configuration for a duplicate")
}

type openCodeConfigDocument struct {
	Info struct {
		Model     json.RawMessage
		Plugins   []json.RawMessage
		Providers map[string]struct {
			Settings map[string]json.RawMessage
		}
	}
}

func readOpenCodeV2Config(ctx context.Context, oc *openCodeCommands) ([]openCodeConfigDocument, error) {
	// Inspect saved sources because the runtime list can be incomplete during startup.
	output, err := oc.output(ctx, "debug", "config")
	if err != nil {
		return nil, fmt.Errorf("read OpenCode configuration: %w", err)
	}
	var documents []openCodeConfigDocument
	if err := json.Unmarshal(output, &documents); err != nil {
		return nil, fmt.Errorf("parse OpenCode configuration: %w", err)
	}
	return documents, nil
}

func checkOpenCodeOllamaHost(documents []openCodeConfigDocument) error {
	const defaultURL = "http://127.0.0.1:11434"
	baseURL := defaultURL
	for _, document := range documents {
		if configured := document.Info.Providers["ollama"].Settings["baseURL"]; configured != nil {
			var value *string
			if err := json.Unmarshal(configured, &value); err == nil && value != nil {
				baseURL = *value
			} else {
				baseURL = defaultURL
			}
		}
	}
	wanted := envconfig.ConnectableHost()
	provider, err := url.Parse(baseURL)
	if err != nil || provider.Hostname() == "" || (provider.Scheme != "http" && provider.Scheme != "https") {
		return errors.New("OpenCode has an invalid providers.ollama.settings.baseURL. Set it to match OLLAMA_HOST or unset OLLAMA_HOST")
	}
	port := provider.Port()
	if port == "" {
		port = "80"
		if provider.Scheme == "https" {
			port = "443"
		}
	}
	providerPath := strings.TrimRight(provider.Path, "/")
	if root, ok := strings.CutSuffix(providerPath, "/v1"); ok {
		providerPath = root
	} else {
		providerPath = strings.TrimSuffix(providerPath, "/api")
	}
	if provider.Scheme == wanted.Scheme && strings.EqualFold(provider.Hostname(), wanted.Hostname()) &&
		port == wanted.Port() && strings.Trim(providerPath, "/") == strings.Trim(wanted.Path, "/") {
		return nil
	}
	if envconfig.Var("OLLAMA_HOST") == "" {
		return fmt.Errorf("OpenCode's Ollama provider uses %s://%s%s. Set OLLAMA_HOST to that endpoint before running an Ollama cloud model", provider.Scheme, provider.Host, providerPath)
	}
	return fmt.Errorf("OpenCode's Ollama provider uses %s://%s%s, but OLLAMA_HOST points to %s. Set providers.ollama.settings.baseURL in OpenCode's config or unset OLLAMA_HOST",
		provider.Scheme, provider.Host, providerPath, wanted)
}

func configuredOpenCodeOllamaPlugins(documents []openCodeConfigDocument) []string {
	var sources []string
	seen := make(map[string]bool)
	for _, document := range documents {
		for _, entry := range document.Info.Plugins {
			var source string
			if json.Unmarshal(entry, &source) != nil {
				var config struct{ Package string }
				if json.Unmarshal(entry, &config) == nil {
					source = config.Package
				}
			}
			repository := openCodePluginRepository(source)
			if !seen[source] && (repository == openCodePluginRepo || repository == openCodePrototypeRepo) {
				sources = append(sources, source)
				seen[source] = true
			}
		}
	}
	return sources
}

func openCodePluginRepository(source string) string {
	base, _, _ := strings.Cut(source, "#")
	if repository, ok := strings.CutPrefix(base, "github:"); ok {
		return strings.TrimSuffix(strings.ToLower(repository), ".git")
	}
	remote, err := url.Parse(strings.TrimPrefix(base, "git+"))
	if err != nil || !strings.EqualFold(remote.Hostname(), "github.com") {
		return ""
	}
	return strings.TrimSuffix(strings.ToLower(strings.Trim(remote.Path, "/")), ".git")
}

func openCodeOutput(ctx context.Context, path string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, path, args...)
	// An npm launcher can leave a child holding the output pipe when canceled.
	cmd.WaitDelay = time.Second
	return cmd.Output()
}

func openCodeDefaultServicePort(version string) int {
	// These defaults come from the released OpenCode 2.4 service configuration.
	if semver.MajorMinor(version) != "v2.4" || semver.Prerelease(version) != "" {
		return 0
	}
	if openCodeGOOS == "windows" {
		return 28894
	}
	return 49374
}

func listOpenCodePlugins(ctx context.Context, oc *openCodeCommands, defaultPort int) ([]byte, error) {
	if !openCodePortListening(ctx, defaultPort) || !canUseTemporaryOpenCodeService(ctx, oc.path) {
		output, err := oc.output(ctx, "plugin", "list")
		var failure *exec.ExitError
		if !errors.As(err, &failure) || !openCodePortInUse.Match(failure.Stderr) ||
			!canUseTemporaryOpenCodeService(ctx, oc.path) {
			return output, err
		}
	}
	if err := oc.startTemporary(ctx); err != nil {
		return nil, err
	}
	fmt.Fprintln(os.Stderr, "OpenCode's default port is busy. Using a temporary server for this launch.")
	return oc.output(ctx, "plugin", "list")
}

func openCodePortListening(ctx context.Context, port int) bool {
	if port == 0 {
		return false
	}
	dialer := net.Dialer{Timeout: 100 * time.Millisecond}
	conn, err := dialer.DialContext(ctx, "tcp4", net.JoinHostPort("127.0.0.1", strconv.Itoa(port)))
	if err != nil {
		return false
	}
	conn.Close()
	return true
}

func canUseTemporaryOpenCodeService(ctx context.Context, path string) bool {
	// Both commands share this budget, including OpenCode's process startup.
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	config, err := readOpenCodeServiceConfig(ctx, path)
	if err != nil || config.Port != 0 || config.Hostname != "" || config.Disabled || len(config.Remote) != 0 {
		return false
	}
	// Keep using any existing managed service rather than starting another one.
	status, err := openCodeOutput(ctx, path, "service", "status")
	return err == nil && strings.TrimSpace(string(status)) == "stopped"
}
