package launch

import (
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strings"
)

// IntegrationInstallSpec describes how launcher should detect and guide installation.
type IntegrationInstallSpec struct {
	CheckInstalled  func() bool
	EnsureInstalled func() error
	URL             string
	Command         []string
}

// IntegrationSpec is the canonical registry entry for one integration.
type IntegrationSpec struct {
	Name        string
	Runner      Runner
	Aliases     []string
	Hidden      bool
	Description string
	Install     IntegrationInstallSpec
}

// IntegrationInfo contains display information about a registered integration.
type IntegrationInfo struct {
	Name        string
	DisplayName string
	Description string
}

var launcherIntegrationOrder = []string{"claude", "chatgpt", "hermes", "openclaw", "opencode", "hermes-desktop", "codex", "copilot", "omp", "cline", "droid", "dsh", "pi", "pool", "qwen"}

var integrationSpecs = []*IntegrationSpec{
	{
		Name:        "claude",
		Runner:      &Claude{},
		Description: "Anthropic's coding tool with subagents",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, err := (&Claude{}).findPath()
				return err == nil
			},
			EnsureInstalled: func() error {
				_, err := ensureClaudeInstalled()
				return err
			},
			URL: "https://code.claude.com/docs/en/quickstart",
		},
	},
	{
		Name:        "claude-desktop",
		Runner:      &ClaudeDesktop{},
		Aliases:     []string{"claude-app"},
		Hidden:      true,
		Description: "Use Ollama models in Claude Desktop",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				return ClaudeDesktopInstalled()
			},
			URL: "https://claude.com/download",
		},
	},
	{
		Name:        "cline",
		Runner:      &Cline{},
		Description: "Autonomous coding agent with parallel execution",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, err := exec.LookPath("cline")
				return err == nil
			},
			EnsureInstalled: func() error {
				_, err := ensureClineInstalled()
				return err
			},
			Command: []string{"npm", "install", "-g", "cline@latest"},
		},
	},
	{
		Name:        "codex",
		Runner:      &Codex{},
		Description: "OpenAI's open-source coding agent",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, err := exec.LookPath("codex")
				return err == nil
			},
			URL:     "https://developers.openai.com/codex/cli/",
			Command: []string{"npm", "install", "-g", "@openai/codex"},
		},
	},
	{
		Name:        chatGPTIntegrationName,
		Runner:      &CodexApp{},
		Aliases:     []string{codexAppIntegrationName, "codex-desktop", "codex-gui"},
		Description: "Use Ollama models in ChatGPT",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				return codexAppInstalled()
			},
			URL: "https://chatgpt.com/download",
		},
	},
	{
		Name:        "kimi",
		Runner:      &Kimi{},
		Description: "Moonshot's coding agent for terminal and IDEs",
		Hidden:      true,
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, err := findKimiBinary()
				return err == nil
			},
			EnsureInstalled: func() error {
				_, err := ensureKimiInstalled()
				return err
			},
			URL: "https://moonshotai.github.io/kimi-code/en/guides/getting-started.html",
		},
	},
	{
		Name:        "mcode",
		Runner:      &MCode{},
		Aliases:     []string{"minimax-code", "minimax"},
		Description: "MiniMax's terminal coding agent",
		Hidden:      true,
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, err := findMCodeBinary()
				return err == nil
			},
			EnsureInstalled: func() error {
				_, err := ensureMCodeInstalled()
				return err
			},
			URL:     "https://www.npmjs.com/package/@minimax-ai/code",
			Command: []string{"npm", "install", "-g", "@minimax-ai/code"},
		},
	},
	{
		Name:        "muse",
		Runner:      &Muse{},
		Aliases:     []string{"muse-code"},
		Description: "Meta's agentic coding CLI",
		Hidden:      true,
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, err := findMuse()
				return err == nil
			},
			EnsureInstalled: func() error {
				_, err := ensureMuseInstalled()
				return err
			},
			Command: museInstallCommand,
		},
	},
	{
		Name:        "copilot",
		Runner:      &Copilot{},
		Aliases:     []string{"copilot-cli"},
		Description: "GitHub's AI coding agent for the terminal",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, err := (&Copilot{}).findPath()
				return err == nil
			},
			URL: "https://github.com/features/copilot/cli/",
		},
	},
	{
		Name:        "droid",
		Runner:      &Droid{},
		Description: "Factory's coding agent across terminal and IDEs",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, err := exec.LookPath("droid")
				return err == nil
			},
			URL: "https://docs.factory.ai/cli/getting-started/quickstart",
		},
	},
	{
		Name:        deepSeekHarnessIntegrationName,
		Runner:      &DeepSeekHarness{},
		Aliases:     []string{"deepseek-harness"},
		Description: "DeepSeek's open-source agent harness",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, err := deepSeekHarnessLookPath("dsh")
				return err == nil
			},
			EnsureInstalled: func() error {
				_, err := ensureDeepSeekHarnessInstalled()
				return err
			},
			URL:     "https://github.com/deepseek-ai/deepseek-harness",
			Command: []string{"npm", "install", "-g", deepSeekHarnessNpmPackage},
		},
	},
	{
		Name:        "opencode",
		Runner:      &OpenCode{},
		Description: "Anomaly's open-source coding agent",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, ok := findOpenCode()
				return ok
			},
			EnsureInstalled: func() error {
				_, err := ensureOpenCodeInstalled()
				return err
			},
			URL: "https://opencode.ai",
		},
	},
	{
		Name:        "omp",
		Runner:      &OMP{},
		Description: "AI coding agent with IDE integration",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, err := (&OMP{}).findPath()
				return err == nil
			},
			URL: "https://omp.sh",
		},
	},
	{
		Name:        "openclaw",
		Runner:      &Openclaw{},
		Aliases:     []string{"clawdbot", "moltbot"},
		Description: "Personal AI with 100+ skills",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				if _, err := exec.LookPath("openclaw"); err == nil {
					return true
				}
				if _, err := exec.LookPath("clawdbot"); err == nil {
					return true
				}
				return false
			},
			EnsureInstalled: func() error {
				_, err := ensureOpenclawInstalled()
				return err
			},
			URL: "https://docs.openclaw.ai",
		},
	},
	{
		Name:        "pi",
		Runner:      &Pi{},
		Description: "Minimal AI agent toolkit with plugin support",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, err := exec.LookPath("pi")
				return err == nil
			},
			EnsureInstalled: func() error {
				_, err := ensurePiInstalled()
				return err
			},
			Command: []string{"npm", "install", "-g", "@earendil-works/pi-coding-agent@latest"},
		},
	},
	{
		Name:        "pool",
		Runner:      &Poolside{},
		Description: "Poolside's software agent for enterprise development",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, err := exec.LookPath("pool")
				return err == nil
			},
			URL: "https://github.com/poolsideai/pool",
		},
	},
	{
		Name:        "hermes",
		Runner:      &Hermes{},
		Description: "Self-improving AI agent built by Nous Research",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				return (&Hermes{}).installed()
			},
			EnsureInstalled: func() error {
				return (&Hermes{}).ensureInstalled()
			},
			URL: "https://hermes-agent.nousresearch.com/docs/getting-started/installation/",
		},
	},
	{
		Name:        "hermes-desktop",
		Runner:      &HermesDesktop{},
		Description: "Desktop app for Hermes Agent by Nous Research",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				return (&Hermes{}).installed()
			},
			EnsureInstalled: func() error {
				return (&Hermes{}).ensureInstalledFor("hermes-desktop")
			},
			URL: "https://hermes-agent.nousresearch.com/docs/getting-started/installation/",
		},
	},
	{
		Name:        "vscode",
		Runner:      &VSCode{},
		Aliases:     []string{"code"},
		Description: "Microsoft's open-source AI code editor",
		Hidden:      true,
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				return (&VSCode{}).findBinary() != ""
			},
			URL: "https://code.visualstudio.com",
		},
	},
	{
		Name:        "qwen",
		Runner:      &Qwen{},
		Description: "Qwen's AI coding agent with tool use",
		Install: IntegrationInstallSpec{
			CheckInstalled: func() bool {
				_, err := (&Qwen{}).findPath()
				return err == nil
			},
			EnsureInstalled: func() error {
				_, err := ensureQwenInstalled()
				return err
			},
			URL: "https://qwen.ai/qwencode",
		},
	},
}

var integrationSpecsByName map[string]*IntegrationSpec

func init() {
	rebuildIntegrationSpecIndexes()
}

func hyperlink(url, text string) string {
	return fmt.Sprintf("\033]8;;%s\033\\%s\033]8;;\033\\", url, text)
}

func rebuildIntegrationSpecIndexes() {
	integrationSpecsByName = make(map[string]*IntegrationSpec, len(integrationSpecs))

	canonical := make(map[string]bool, len(integrationSpecs))
	for _, spec := range integrationSpecs {
		key := strings.ToLower(spec.Name)
		if key == "" {
			panic("launch: integration spec missing name")
		}
		if canonical[key] {
			panic(fmt.Sprintf("launch: duplicate integration name %q", key))
		}
		canonical[key] = true
		integrationSpecsByName[key] = spec
	}

	seenAliases := make(map[string]string)
	for _, spec := range integrationSpecs {
		for _, alias := range spec.Aliases {
			key := strings.ToLower(alias)
			if key == "" {
				panic(fmt.Sprintf("launch: integration %q has empty alias", spec.Name))
			}
			if canonical[key] {
				panic(fmt.Sprintf("launch: alias %q collides with canonical integration name", key))
			}
			if owner, exists := seenAliases[key]; exists {
				panic(fmt.Sprintf("launch: alias %q collides between %q and %q", key, owner, spec.Name))
			}
			seenAliases[key] = spec.Name
			integrationSpecsByName[key] = spec
		}
	}

	orderSeen := make(map[string]bool, len(launcherIntegrationOrder))
	for _, name := range launcherIntegrationOrder {
		key := strings.ToLower(name)
		if orderSeen[key] {
			panic(fmt.Sprintf("launch: duplicate launcher order entry %q", key))
		}
		orderSeen[key] = true

		spec, ok := integrationSpecsByName[key]
		if !ok {
			panic(fmt.Sprintf("launch: unknown launcher order entry %q", key))
		}
		if spec.Name != key {
			panic(fmt.Sprintf("launch: launcher order entry %q must use canonical name, not alias", key))
		}
		if spec.Hidden {
			panic(fmt.Sprintf("launch: hidden integration %q cannot appear in launcher order", key))
		}
	}
}

// LookupIntegrationSpec resolves either a canonical integration name or alias to its spec.
func LookupIntegrationSpec(name string) (*IntegrationSpec, error) {
	spec, ok := integrationSpecsByName[strings.ToLower(name)]
	if !ok {
		return nil, fmt.Errorf("unknown integration: %s", name)
	}
	return spec, nil
}

// LookupIntegration resolves a registry name to the canonical key and runner.
func LookupIntegration(name string) (string, Runner, error) {
	spec, err := LookupIntegrationSpec(name)
	if err != nil {
		return "", nil, err
	}
	return spec.Name, spec.Runner, nil
}

// ListVisibleIntegrationSpecs returns the canonical integrations that should appear in interactive UIs.
func ListVisibleIntegrationSpecs() []IntegrationSpec {
	visible := make([]IntegrationSpec, 0, len(integrationSpecs))
	for _, spec := range integrationSpecs {
		if spec.Hidden {
			continue
		}
		if supported, ok := spec.Runner.(SupportedIntegration); ok && supported.Supported() != nil {
			continue
		}
		if spec.Name == "pool" && poolsideGOOS == "windows" {
			continue
		}
		visible = append(visible, *spec)
	}

	orderRank := make(map[string]int, len(launcherIntegrationOrder))
	for i, name := range launcherIntegrationOrder {
		orderRank[name] = i + 1
	}

	slices.SortFunc(visible, func(a, b IntegrationSpec) int {
		aRank, bRank := orderRank[a.Name], orderRank[b.Name]
		if aRank > 0 && bRank > 0 {
			return aRank - bRank
		}
		if aRank > 0 {
			return -1
		}
		if bRank > 0 {
			return 1
		}
		return strings.Compare(a.Name, b.Name)
	})

	return visible
}

// ListIntegrationInfos returns the registered integrations in launcher display order.
func ListIntegrationInfos() []IntegrationInfo {
	visible := ListVisibleIntegrationSpecs()
	infos := make([]IntegrationInfo, 0, len(visible))
	for _, spec := range visible {
		infos = append(infos, IntegrationInfo{
			Name:        spec.Name,
			DisplayName: spec.Runner.String(),
			Description: spec.Description,
		})
	}
	return infos
}

// IntegrationSelectionItems returns the sorted integration items shown by launcher selection UIs.
func IntegrationSelectionItems() ([]ModelItem, error) {
	visible := ListVisibleIntegrationSpecs()
	if len(visible) == 0 {
		return nil, fmt.Errorf("no integrations available")
	}

	items := make([]ModelItem, 0, len(visible))
	for _, spec := range visible {
		description := spec.Runner.String()
		if conn, err := loadStoredIntegrationConfig(spec.Name); err == nil && len(conn.Models) > 0 {
			description = fmt.Sprintf("%s (%s)", spec.Runner.String(), conn.Models[0])
		}
		items = append(items, ModelItem{Name: spec.Name, Description: description})
	}
	return items, nil
}

// IsIntegrationInstalled checks if an integration binary is installed.
func IsIntegrationInstalled(name string) bool {
	integration, err := integrationFor(name)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Ollama couldn't find integration %q, so it'll show up as not installed.\n", name)
		return false
	}
	return integration.installed
}

// integration is resolved registry metadata used by launcher state and install checks.
// It combines immutable registry spec data with computed runtime traits.
type integration struct {
	spec            *IntegrationSpec
	installed       bool
	autoInstallable bool
	editor          bool
	installHint     string
}

// integrationFor resolves an integration name into the canonical spec plus
// derived launcher/install traits used across registry and launch flows.
func integrationFor(name string) (integration, error) {
	spec, err := LookupIntegrationSpec(name)
	if err != nil {
		return integration{}, err
	}

	installed := true
	if spec.Install.CheckInstalled != nil {
		installed = spec.Install.CheckInstalled()
	}

	_, editor := spec.Runner.(Editor)
	hint := ""
	if spec.Install.URL != "" {
		hint = "Install from " + hyperlink(spec.Install.URL, spec.Install.URL)
	} else if len(spec.Install.Command) > 0 {
		hint = "Install with: " + strings.Join(spec.Install.Command, " ")
	}

	return integration{
		spec:            spec,
		installed:       installed,
		autoInstallable: spec.Install.EnsureInstalled != nil,
		editor:          editor,
		installHint:     hint,
	}, nil
}

// EnsureIntegrationInstalled installs auto-installable integrations when missing.
func EnsureIntegrationInstalled(name string, runner Runner) error {
	integration, err := integrationFor(name)
	if err != nil {
		return fmt.Errorf("%s is not installed", runner)
	}

	if supported, ok := runner.(SupportedIntegration); ok {
		if err := supported.Supported(); err != nil {
			return err
		}
	}

	if integration.spec.Name == "pool" && poolsideGOOS == "windows" {
		return poolsideUnsupportedError()
	}

	if integration.installed {
		return nil
	}
	if integration.autoInstallable {
		return integration.spec.Install.EnsureInstalled()
	}

	switch {
	case integration.spec.Install.URL != "":
		return fmt.Errorf("%s is not installed, install from %s", integration.spec.Name, integration.spec.Install.URL)
	case len(integration.spec.Install.Command) > 0:
		return fmt.Errorf("%s is not installed, install with: %s", integration.spec.Name, strings.Join(integration.spec.Install.Command, " "))
	default:
		return fmt.Errorf("%s is not installed", runner)
	}
}
