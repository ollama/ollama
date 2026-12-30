package launch

import (
	"strings"
	"testing"
)

// Launcher state and metadata tests shouldn't query the host's desktop apps.
// On Windows a single lookup can start PowerShell and enumerate the Start menu.
func stubDesktopInstallChecks(t *testing.T) {
	t.Helper()
	for _, name := range []string{"chatgpt", "claude-desktop"} {
		spec, err := LookupIntegrationSpec(name)
		if err != nil {
			t.Fatal(err)
		}
		check := spec.Install.CheckInstalled
		spec.Install.CheckInstalled = func() bool { return false }
		t.Cleanup(func() { spec.Install.CheckInstalled = check })
	}
}

// OverrideIntegration replaces one registry entry's runner for tests and returns a restore function.
func OverrideIntegration(name string, runner Runner) func() {
	spec, err := LookupIntegrationSpec(name)
	if err != nil {
		key := strings.ToLower(name)
		integrationSpecsByName[key] = &IntegrationSpec{Name: key, Runner: runner}
		return func() {
			delete(integrationSpecsByName, key)
		}
	}

	original := spec.Runner
	spec.Runner = runner
	return func() {
		spec.Runner = original
	}
}
