//go:build darwin || windows

package main

import (
	"context"
	"errors"
	"log/slog"
	"os"
	"sync"
	"syscall"

	"github.com/ollama/ollama/app/ui"
	"github.com/ollama/ollama/app/updater"
)

var desktopUpdate = updateController{
	install: func(reopen string) error {
		return appUpdater.Install(updater.InstallOptions{RestoreWindow: reopen, ProgressShown: updateProgressShown})
	},
	restart: restartAfterUpdate,
	pending: func() bool {
		r, err := appUpdater.Pending()
		return err == nil && r != nil
	},
	show: func(state ui.UpdateState, version string) {
		if page != nil {
			page.SetUpdate(state, version)
		}
		setNativeUpdate(state, version)
	},
	report: showUpdateError,
}

// The window and native menus can both request the same update. Keep the
// action disabled until preparation fails or the replacement takes over.
type updateController struct {
	mu      sync.Mutex
	state   ui.UpdateState
	version string
	install func(string) error
	restart func(string) error
	pending func() bool
	show    func(ui.UpdateState, string)
	report  func(string)
}

func (c *updateController) offer(version string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.state == ui.UpdateInstalling {
		return
	}
	if version != "" || c.state == ui.UpdateNone {
		c.version = version
	}
	c.state = ui.UpdateReady
	c.show(c.state, c.version)
}

// The caller captures the window before a progress dialog or authorization
// prompt takes focus. An empty value means return to the background.
func (c *updateController) start(reopen string) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.state != ui.UpdateReady {
		return nil
	}
	c.state = ui.UpdateInstalling
	c.show(c.state, c.version)
	go c.run(reopen)
	return nil
}

func (c *updateController) run(reopen string) {
	err := c.install(reopen)
	installed := err == nil
	if installed {
		err = c.restart(reopen)
		if err == nil {
			return
		}
	}

	// An invalid download is discarded. A cancelled prompt or a local
	// failure leaves the same download available for another attempt.
	c.mu.Lock()
	c.state = ui.UpdateNone
	retry := !installed && c.pending()
	if retry {
		c.state = ui.UpdateReady
	}
	c.show(c.state, c.version)
	c.mu.Unlock()

	if errors.Is(err, context.Canceled) {
		return
	}
	slog.Warn("manual update failed", "error", err)
	switch {
	case installed:
		c.report("Ollama was updated but couldn’t restart. Quit and reopen Ollama.")
	case errors.Is(err, updater.ErrUpdateObsolete):
		c.report("This update no longer applies. Reopen Ollama to use the installed version.")
	case !retry:
		c.report("This update is no longer available. Ollama will check again automatically.")
	case errors.Is(err, context.DeadlineExceeded):
		c.report("Preparing the update took too long. Please try again.")
	case errors.Is(err, os.ErrPermission), errors.Is(err, syscall.EROFS):
		c.report("Ollama needs write access to its install folder. Check permissions and try again.")
	case errors.Is(err, syscall.ENOSPC):
		c.report("There isn’t enough disk space to install the update. Free some space and try again.")
	default:
		c.report("Ollama couldn’t install the update. Please try again.")
	}
}
