package launch

import (
	"bufio"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"os/exec"
	"strings"
	"time"
)

type openCodeCommands struct {
	path       string
	connection []string
	temporary  *openCodeTemporaryService
}

// command runs the original invocation, which already contains any caller flags.
func (o *openCodeCommands) command(ctx context.Context, args ...string) *exec.Cmd {
	if o.temporary == nil {
		return exec.CommandContext(ctx, o.path, args...)
	}
	cmd := exec.CommandContext(ctx, o.path, append([]string{"--server", o.temporary.url}, args...)...)
	cmd.Env = append(os.Environ(), "OPENCODE_PASSWORD="+o.temporary.password)
	return cmd
}

func (o *openCodeCommands) serviceCommand(ctx context.Context, args ...string) *exec.Cmd {
	return o.command(ctx, append(args, o.connection...)...)
}

func (o *openCodeCommands) output(ctx context.Context, args ...string) ([]byte, error) {
	cmd := o.serviceCommand(ctx, args...)
	// An npm launcher can leave a child holding the output pipe when canceled.
	cmd.WaitDelay = time.Second
	return cmd.Output()
}

func (o *openCodeCommands) readJSON(ctx context.Context, value any, args ...string) error {
	data, err := o.output(ctx, args...)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, value)
}

func waitForOpenCodeRetry(ctx context.Context, interval time.Duration) bool {
	select {
	case <-ctx.Done():
		return false
	case <-time.After(interval):
		return ctx.Err() == nil
	}
}

type openCodeTemporaryService struct {
	url      string
	password string
	stop     func()
}

type openCodeServiceConfig struct {
	Port     int
	Hostname string
	Disabled bool
	Remote   json.RawMessage
	CORS     []string
	Env      map[string]string
}

func readOpenCodeServiceConfig(ctx context.Context, path string) (openCodeServiceConfig, error) {
	var config openCodeServiceConfig
	output, err := openCodeOutput(ctx, path, "service", "get")
	if err != nil {
		return config, fmt.Errorf("read OpenCode service settings: %w", err)
	}
	if err := json.Unmarshal(output, &config); err != nil {
		// The response can contain credentials in saved environment values.
		return config, errors.New("could not parse OpenCode service settings")
	}
	return config, nil
}

func (o *openCodeCommands) closeTemporary() {
	if o.temporary != nil {
		o.temporary.stop()
		o.temporary = nil
	}
}

func (o *openCodeCommands) startTemporary(ctx context.Context) error {
	o.closeTemporary()
	check, cancelCheck := context.WithTimeout(ctx, 5*time.Second)
	config, err := readOpenCodeServiceConfig(check, o.path)
	cancelCheck()
	if err != nil {
		return err
	}
	args := []string{"serve", "--stdio", "--hostname", "127.0.0.1", "--port", "0"}
	for _, origin := range config.CORS {
		args = append(args, "--cors", origin)
	}
	environment := os.Environ()
	for name, value := range config.Env {
		// OpenCode also preserves its original state directory for service
		// discovery. Use our own password for the temporary server's lease.
		if strings.EqualFold(name, "XDG_STATE_HOME") || strings.EqualFold(name, "OPENCODE_PASSWORD") ||
			strings.EqualFold(name, "OPENCODE_SERVER_PASSWORD") {
			continue
		}
		if name == "" || strings.ContainsAny(name, "=\x00") || strings.ContainsRune(value, '\x00') {
			return errors.New("invalid saved OpenCode service environment")
		}
		environment = append(environment, name+"="+value)
	}
	password := rand.Text()
	cmd := exec.CommandContext(ctx, o.path, args...)
	cmd.Env = append(environment, "OPENCODE_PASSWORD="+password)
	cmd.Stderr = os.Stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	defer func() {
		if o.temporary == nil {
			stdin.Close()
		}
	}()
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start temporary OpenCode server: %w", err)
	}

	line := make(chan string, 1)
	done := make(chan struct{})
	go func() {
		defer close(done)
		scanner := bufio.NewScanner(stdout)
		scanner.Scan()
		line <- scanner.Text()
		for scanner.Scan() {
		}
		cmd.Wait()
	}()
	// OpenCode's stdio server uses EOF as its lifetime lease. It also shuts
	// down when the launch process exits before it can run cleanup.
	stop := func() {
		stdin.Close()
		select {
		case <-done:
		case <-time.After(3 * time.Second):
			_ = cmd.Process.Kill()
		}
	}
	ready, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	select {
	case output := <-line:
		var report struct{ URL string }
		if err := json.Unmarshal([]byte(output), &report); err == nil {
			if endpoint, err := url.Parse(report.URL); err == nil && endpoint.Scheme == "http" &&
				endpoint.Hostname() == "127.0.0.1" && endpoint.Port() != "" {
				o.temporary = &openCodeTemporaryService{url: report.URL, password: password, stop: stop}
				return nil
			}
		}
		stop()
		return errors.New("temporary OpenCode server did not report a loopback endpoint")
	case <-ready.Done():
		stop()
		return fmt.Errorf("start temporary OpenCode server: %w", ready.Err())
	}
}
