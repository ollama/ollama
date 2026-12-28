//go:build darwin

package main

import (
	"errors"

	"github.com/ollama/ollama/app/webview"
	"github.com/ollama/ollama/cmd/launch"
)

func claudeDesktopConnectionResult(err error) claudeDesktopActionResult {
	result := claudeDesktopActionResult{Status: getClaudeDesktopConnectionSummary()}
	if err != nil {
		result.Error = err.Error()
		result.RestartConfirmationRequired = errors.Is(err, launch.ErrClaudeDesktopRestartConfirmationRequired)
	}
	return result
}

func bindClaudeDesktop(wv webview.WebView) {
	wv.Bind("getClaudeDesktopConnectionSummary", func() claudeDesktopStatus {
		return getClaudeDesktopConnectionSummary()
	})
	wv.Bind("getClaudeDesktopRequestCount", func() uint64 {
		return claudeDesktopRequestCount()
	})

	wv.Bind("setClaudeDesktopConnected", func(enabled, restartConfirmed bool) claudeDesktopActionResult {
		return claudeDesktopConnectionResult(setClaudeDesktopConnection(enabled, restartConfirmed))
	})

	wv.Bind("prepareClaudeDesktopConnection", func(restartConfirmed ...bool) claudeDesktopActionResult {
		// Legacy webviews omit the argument. Only an explicit true grants consent.
		confirmed := len(restartConfirmed) == 1 && restartConfirmed[0]
		return claudeDesktopConnectionResult(prepareClaudeDesktopConnection(confirmed))
	})

	wv.Bind("openClaudeDesktop", func() string {
		if err := openClaudeDesktopApplication(); err != nil {
			return err.Error()
		}
		return ""
	})

	wv.Bind("installClaudeDesktop", func() claudeDesktopInstallResult {
		return requestClaudeDesktopInstall()
	})

	wv.Bind("applyClaudeDesktopMappings", func(mappings map[string]string, restartConfirmed bool) claudeDesktopActionResult {
		applied, err := applyClaudeDesktopMappings(mappings, restartConfirmed)
		result := claudeDesktopActionResult{
			Status:          getClaudeDesktopConnectionStatus(),
			MappingsApplied: applied,
		}
		if err != nil {
			result.Error = err.Error()
			result.RestartConfirmationRequired = errors.Is(err, launch.ErrClaudeDesktopRestartConfirmationRequired)
		}
		return result
	})
	wv.Bind("resetClaudeDesktopMappings", func(restartConfirmed bool) claudeDesktopActionResult {
		applied, err := resetClaudeDesktopMappings(restartConfirmed)
		result := claudeDesktopActionResult{
			Status:          getClaudeDesktopConnectionStatus(),
			MappingsApplied: applied,
		}
		if err != nil {
			result.Error = err.Error()
			result.RestartConfirmationRequired = errors.Is(err, launch.ErrClaudeDesktopRestartConfirmationRequired)
		}
		return result
	})

	wv.Bind("setClaudeDesktopAutoMode", func(enabled, restartConfirmed bool) claudeDesktopActionResult {
		err := setClaudeDesktopAutoMode(enabled, restartConfirmed)
		result := claudeDesktopActionResult{Status: getClaudeDesktopConnectionStatus()}
		if err != nil {
			result.Error = err.Error()
			result.RestartConfirmationRequired = errors.Is(err, launch.ErrClaudeDesktopRestartConfirmationRequired)
		}
		return result
	})
}
