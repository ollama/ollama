//go:build linux

package cmd

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/internal/service"
	"github.com/ollama/ollama/internal/tray"
)

func newTrayCmd() *cobra.Command {
	var (
		interval   time.Duration
		execPath   string
		statusOnly bool
		asJSON     bool
	)
	cmd := &cobra.Command{
		Use:   "tray",
		Short: "Run the Ollama tray icon",
		Long: `Run an Ollama icon in the desktop tray.

The tray shows whether the server is running, its version, the loaded models,
and lets you start, stop, restart, or unload models. It uses the StatusNotifierItem
protocol, which is supported directly by KDE, XFCE and Cinnamon. On GNOME,
install the AppIndicator extension first.

If Ollama is managed by the system-wide systemd service, the tray is read-only
and only displays information. If Ollama is not running and no system service
exists, the tray can install and manage a per-user systemd service.

To start the tray automatically, add "ollama tray" to your desktop's autostart
applications.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if asJSON && !statusOnly {
				return errors.New("--json requires --status")
			}
			mgr := service.NewManager(execPath)
			if statusOnly {
				st := mgr.Status(cmd.Context())
				if asJSON {
					enc := json.NewEncoder(os.Stdout)
					enc.SetIndent("", "  ")
					return enc.Encode(st)
				}
				fmt.Print(st.String())
				return nil
			}
			if interval < time.Second {
				return errors.New("--interval must be at least 1s")
			}
			ctx, stop := signal.NotifyContext(cmd.Context(), os.Interrupt, syscall.SIGTERM)
			defer stop()
			return tray.Run(ctx, mgr, tray.Options{Interval: interval})
		},
	}
	cmd.Flags().DurationVar(&interval, "interval", 5*time.Second, "How often to refresh the server status")
	cmd.Flags().StringVar(&execPath, "exec", "", "Path to the ollama binary used when installing the user service")
	cmd.Flags().BoolVar(&statusOnly, "status", false, "Print the current status and exit")
	cmd.Flags().BoolVar(&asJSON, "json", false, "Print the status as JSON (requires --status)")
	return cmd
}
