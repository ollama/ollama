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
	var startupEnv string
	if req.ModelOverride != "" {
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
		default:
			return errors.New("use --model to open a new OpenCode chat or with the OpenCode run command")
		}
	} else if len(args) == 0 && !req.ConfigureOnly {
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
		return errors.New("ollama launch opencode requires OpenCode 2.4.1 or newer in the 2.x series. Update OpenCode and try again")
	}
	if err := ensureOpenCodePlugin(ctx, binary.path, openCodeDefaultServicePort(binary.version)); err != nil {
		return fmt.Errorf("prepare Ollama OpenCode plugin: %w", err)
	}
	if req.ConfigureOnly {
		fmt.Fprintln(os.Stdout, "OpenCode is ready. Run opencode to choose a model in /models.")
		return nil
	}

	if isInteractiveSession() {
		fmt.Fprintln(os.Stderr, "Opening OpenCode...")
	}
	cmd := exec.CommandContext(ctx, binary.path, args...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	if startupEnv != "" {
		cmd.Env = append(os.Environ(), startupEnv)
	}
	return cmd.Run()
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

func ensureOpenCodePlugin(ctx context.Context, path string, defaultPort int) error {
	fmt.Fprintln(os.Stderr, "Checking OpenCode setup...")
	output, err := listOpenCodePlugins(ctx, path, defaultPort)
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

	configured, err := configuredOpenCodeOllamaPlugins(ctx, path)
	if err != nil {
		return err
	}
	if len(configured) == 1 {
		return nil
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
			if _, err := openCodeOutput(ctx, path, "plugin", "remove", source); err != nil {
				return fmt.Errorf("remove duplicate Ollama plugin: %w", err)
			}
		}
		return waitForOneOpenCodeOllamaPlugin(ctx, path)
	}

	for line := range strings.SplitSeq(string(output), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 3 {
			continue
		}
		// OpenCode can list a resolved package before its plugin ID is registered.
		if fields[0] == openCodePluginID || (fields[0] == "-" && fields[1] != "-" && fields[2] == openCodePluginSource) {
			return nil
		}
	}

	fmt.Fprintln(os.Stderr, "Installing the Ollama plugin...")
	cmd := exec.CommandContext(ctx, path, "plugin", "add", openCodePluginSource)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	cmd.WaitDelay = time.Second
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("install %s: %w", openCodePluginSource, err)
	}
	return nil
}

func waitForOneOpenCodeOllamaPlugin(ctx context.Context, path string) error {
	refresh, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()
	for refresh.Err() == nil {
		configured, err := configuredOpenCodeOllamaPlugins(refresh, path)
		if refresh.Err() != nil {
			break
		}
		if err != nil || len(configured) == 1 {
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

func configuredOpenCodeOllamaPlugins(ctx context.Context, path string) ([]string, error) {
	// Inspect saved sources because the runtime list can be incomplete during startup.
	output, err := openCodeOutput(ctx, path, "debug", "config")
	if err != nil {
		return nil, fmt.Errorf("read OpenCode plugin configuration: %w", err)
	}
	var documents []struct {
		Info struct {
			Plugins []json.RawMessage
		}
	}
	if err := json.Unmarshal(output, &documents); err != nil {
		return nil, fmt.Errorf("parse OpenCode plugin configuration: %w", err)
	}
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
	return sources, nil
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

func listOpenCodePlugins(ctx context.Context, path string, defaultPort int) ([]byte, error) {
	if openCodePortListening(ctx, defaultPort) && canMoveOpenCodeService(ctx, path) {
		return listOpenCodePluginsOnFreePort(ctx, path)
	}

	output, err := openCodeOutput(ctx, path, "plugin", "list")
	var failure *exec.ExitError
	if errors.As(err, &failure) && openCodePortInUse.Match(failure.Stderr) && canMoveOpenCodeService(ctx, path) {
		return listOpenCodePluginsOnFreePort(ctx, path)
	}
	return output, err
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

func canMoveOpenCodeService(ctx context.Context, path string) bool {
	// Both commands share this budget, including OpenCode's process startup.
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	data, err := openCodeOutput(ctx, path, "service", "get")
	var config struct {
		Port     int             `json:"port"`
		Hostname string          `json:"hostname"`
		Disabled bool            `json:"disabled"`
		Remote   json.RawMessage `json:"remote"`
	}
	if err != nil || json.Unmarshal(data, &config) != nil || config.Port != 0 || config.Hostname != "" || config.Disabled || len(config.Remote) != 0 {
		return false
	}
	// Changing the port stops the currently registered service.
	status, err := openCodeOutput(ctx, path, "service", "status")
	return err == nil && strings.TrimSpace(string(status)) == "stopped"
}

func listOpenCodePluginsOnFreePort(ctx context.Context, path string) ([]byte, error) {
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		return nil, fmt.Errorf("choose an OpenCode service port: %w", err)
	}
	port := strconv.Itoa(listener.Addr().(*net.TCPAddr).Port)
	listener.Close()
	if _, err := openCodeOutput(ctx, path, "service", "set", "port", port); err != nil {
		return nil, fmt.Errorf("set OpenCode service port %s: %w", port, err)
	}

	output, err := openCodeOutput(ctx, path, "plugin", "list")
	if err == nil {
		fmt.Fprintf(os.Stderr, "OpenCode's default port is busy. Using port %s.\n", port)
		return output, nil
	}

	// Restore the default if our retry failed and the port still matches our change.
	cleanup, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	configured, readErr := openCodeOutput(cleanup, path, "service", "get", "port")
	if readErr == nil && strings.TrimSpace(string(configured)) == port {
		if _, resetErr := openCodeOutput(cleanup, path, "service", "unset", "port"); resetErr != nil {
			err = errors.Join(err, fmt.Errorf("restore OpenCode default service port: %w", resetErr))
		}
	}
	return nil, err
}
