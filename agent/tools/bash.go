package tools

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

const (
	defaultBashTimeout = 3 * time.Minute
	maxBashTimeout     = 15 * time.Minute
	bashWaitDelay      = 1 * time.Second
	maxBashOutputBytes = 60_000
)

type Bash struct {
	Outputs *ShellOutputs
	// Timeout is how long commands may run, in place of the model's choice:
	// as long as they take if it's less than 0.
	Timeout time.Duration
}

func (b *Bash) Name() string {
	return shellToolName()
}

func (b *Bash) Description() string {
	return shellToolDescription()
}

func (b *Bash) Schema() api.ToolFunction {
	props := api.NewToolPropertiesMap()
	props.Set("command", api.ToolProperty{
		Type:        api.PropertyType{"string"},
		Description: shellCommandDescription(),
	})
	if b.Timeout == 0 {
		props.Set("timeout", api.ToolProperty{
			Type:        api.PropertyType{"integer"},
			Description: fmt.Sprintf("Time limit in seconds (1–%d, default %d). Increase for long builds and tests.", maxBashTimeout/time.Second, defaultBashTimeout/time.Second),
		})
	}
	return api.ToolFunction{
		Name:        b.Name(),
		Description: b.Description(),
		Parameters: api.ToolFunctionParameters{
			Type:       "object",
			Properties: props,
			Required:   []string{"command"},
		},
	}
}

func (b *Bash) RequiresApproval(map[string]any, string) bool {
	return true
}

func bashTimeout(args map[string]any) (time.Duration, error) {
	if _, ok := args["timeout"]; !ok {
		return defaultBashTimeout, nil
	}
	seconds, _, err := agent.OptionalIntArg(args, "timeout")
	if err != nil || seconds < 1 || seconds > int(maxBashTimeout/time.Second) {
		return 0, fmt.Errorf("timeout must be a whole number of seconds from 1 to %d", maxBashTimeout/time.Second)
	}
	return time.Duration(seconds) * time.Second, nil
}

func (b *Bash) timeout(args map[string]any) (time.Duration, error) {
	if b.Timeout != 0 {
		return b.Timeout, nil
	}
	return bashTimeout(args)
}

func (b *Bash) ApprovalScopeIn(args map[string]any, workingDir string) string {
	name := b.Name()
	command, _ := args["command"].(string)
	command = strings.TrimSpace(command)
	if command == "" || strings.ContainsRune(command, '\x00') {
		return ""
	}
	wd, err := workingDirAbs(workingDir)
	if err != nil {
		return ""
	}
	timeout, err := b.timeout(args)
	if err != nil {
		return ""
	}
	scope := name + "\x00" + wd + "\x00" + command
	if b.Timeout == 0 && timeout != defaultBashTimeout {
		scope += "\x00" + timeout.String()
	}
	return scope
}

func (b *Bash) Execute(ctx context.Context, toolCtx agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	command, err := agent.RequiredStringArg(args, "command")
	if err != nil {
		return agent.ToolResult{}, err
	}
	if err := rejectUnsafeShellCommand(command); err != nil {
		return agent.ToolResult{}, err
	}
	timeout, err := b.timeout(args)
	if err != nil {
		return agent.ToolResult{}, err
	}
	commandCtx := ctx
	if timeout > 0 {
		var cancel context.CancelFunc
		commandCtx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}

	cmd := newBashCommand(commandCtx, command)
	cmd.WaitDelay = bashWaitDelay
	cmd.Cancel = func() error {
		return killBashCommand(cmd)
	}
	if toolCtx.WorkingDir != "" {
		cmd.Dir = toolCtx.WorkingDir
	}

	var stdout, stderr boundedOutput
	stdout.Limit = maxBashOutputBytes
	stderr.Limit = maxBashOutputBytes
	if toolCtx.Output != nil {
		var mu sync.Mutex
		emit := func(text string) { mu.Lock(); defer mu.Unlock(); toolCtx.Output(text) }
		stdout.emit, stderr.emit = emit, emit
	}
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	log := shellLog{outputs: b.Outputs, threshold: maxBashOutputBytes}
	if b.Outputs != nil {
		if toolCtx.OutputLimit > 0 {
			log.threshold = min(log.threshold, toolCtx.OutputLimit)
		}
		cmd.Stdout = io.MultiWriter(&log, &stdout)
		cmd.Stderr = io.MultiWriter(&log, &stderr)
	}

	err = runBashCommand(cmd)
	var sb strings.Builder
	if stdout.Len() > 0 {
		sb.WriteString(stdout.String("stdout"))
	}
	if stderr.Len() > 0 {
		if sb.Len() > 0 {
			sb.WriteString("\n")
		}
		sb.WriteString("stderr:\n")
		sb.WriteString(stderr.String("stderr"))
	}

	if err != nil {
		switch {
		case errors.Is(err, exec.ErrWaitDelay):
			_ = killBashCommand(cmd)
			err = fmt.Errorf("command output pipes did not close after %s: %w", bashWaitDelay, err)
		case ctx.Err() != nil:
			err = ctx.Err()
		case commandCtx.Err() == context.DeadlineExceeded:
			err = fmt.Errorf("command timed out after %s: %w", timeout, commandCtx.Err())
		}
	}

	// Escaping the result for the prompt can overflow the budget even
	// when the raw output fits the preview.
	if len(log.prefix) > 0 && toolCtx.OutputFits != nil && !toolCtx.OutputFits(sb.String(), err) {
		log.spill()
	}
	content := log.finish().notice() + sb.String()
	if err == nil && content == "" {
		content = "(no output)"
	}
	return agent.ToolResult{Content: content}, err
}

// This blocklist catches common dangerous commands. Tool approval remains the permission boundary.
func rejectUnsafeShellCommand(command string) error {
	switch {
	case hasUnsafeRecursiveDelete(command):
		return fmt.Errorf("refusing to run unsafe command: recursive delete target is too broad")
	case readsCredentialPath(command):
		return fmt.Errorf("refusing to run unsafe command: credential file reads are not allowed")
	default:
		return nil
	}
}

func hasUnsafeRecursiveDelete(command string) bool {
	// Scan segments separately to keep later commands' arguments out of the deletion targets.
	for _, segment := range shellSegments(command) {
		fields := shellSafetyFields(segment)
		for i, field := range fields {
			if isRMCommand(field) && rmCommandDeletesUnsafeTarget(fields[i+1:]) {
				return true
			}
			if isPowerShellDeleteCommand(field) && powerShellDeleteCommandDeletesUnsafeTarget(fields[i+1:]) {
				return true
			}
		}
	}
	return false
}

// Keep parentheses in the segment so a command substitution remains part of the target being checked.
func shellSegments(command string) []string {
	command = strings.ToLower(command)
	var segments []string
	for _, segment := range strings.FieldsFunc(command, func(r rune) bool {
		switch r {
		case ';', '&', '|', '\n', '\r':
			return true
		}
		return false
	}) {
		if segment = strings.TrimSpace(segment); segment != "" {
			segments = append(segments, segment)
		}
	}
	return segments
}

func rmCommandDeletesUnsafeTarget(fields []string) bool {
	var flags string
	for _, field := range fields {
		if field == "--" {
			continue
		}
		if strings.HasPrefix(field, "-") {
			flags += field
			continue
		}
		if strings.Contains(flags, "r") && strings.Contains(flags, "f") && isUnsafeDeleteTarget(field) {
			return true
		}
	}
	return false
}

func powerShellDeleteCommandDeletesUnsafeTarget(fields []string) bool {
	var recurse, force bool
	var targets []string
	for _, field := range fields {
		switch field {
		case "-r", "-recurse", "-recursive":
			recurse = true
		case "-f", "-force":
			force = true
		default:
			if !strings.HasPrefix(field, "-") {
				targets = append(targets, field)
			}
		}
	}
	if !recurse || !force {
		return false
	}
	for _, target := range targets {
		if isUnsafeDeleteTarget(target) {
			return true
		}
	}
	return false
}

func readsCredentialPath(command string) bool {
	fields := shellSafetyFields(command)
	if !hasCredentialReadVerb(fields) {
		return false
	}
	normalized := shellSafetyText(command)
	for _, fragment := range []string{
		"/.ssh/id_rsa",
		"/.ssh/id_dsa",
		"/.ssh/id_ecdsa",
		"/.ssh/id_ed25519",
		"/.ssh/config",
		"/.ssh/known_hosts",
		"/.aws/credentials",
		"/.aws/config",
		"/.config/gcloud/application_default_credentials.json",
		"/.kube/config",
		"/.netrc",
		"/.npmrc",
		"/.docker/config.json",
		"/.config/gh/hosts.yml",
		"/.gnupg/",
		"/etc/shadow",
	} {
		if strings.Contains(normalized, fragment) {
			return true
		}
	}
	return false
}

func hasCredentialReadVerb(fields []string) bool {
	for _, field := range fields {
		switch field {
		case "cat", "less", "more", "head", "tail", "type", "get-content", "gc", "select-string", "grep", "rg", "sed", "awk":
			return true
		case "env", "printenv":
			return true
		}
	}
	return false
}

func isRMCommand(field string) bool {
	return field == "rm" || strings.HasSuffix(field, "/rm")
}

func isPowerShellDeleteCommand(field string) bool {
	switch field {
	case "remove-item", "del", "erase", "rd", "rmdir":
		return true
	default:
		return false
	}
}

func isUnsafeDeleteTarget(target string) bool {
	if target == "." || target == "./" || target == "*" {
		return true
	}
	if target == "/*" {
		return true
	}
	target = strings.TrimSuffix(target, "/*")
	for _, prefix := range []string{"~/", "$home/", "${home}/", "$env:home/", "$env:userprofile/", "%userprofile%/"} {
		if strings.HasPrefix(target, prefix) {
			return true
		}
	}
	for _, prefix := range []string{"/etc/", "/bin/", "/sbin/", "/usr/", "/var/", "/lib/", "/library/", "/system/", "/applications/", "c:/windows/", "c:/program files/"} {
		if strings.HasPrefix(target, prefix) {
			return true
		}
	}
	for _, exact := range []string{"/", "~", "$home", "${home}", "$env:home", "$env:userprofile", "%userprofile%", "c:", "c:/", "/etc", "/bin", "/sbin", "/usr", "/var", "/lib", "/library", "/system", "/applications", "c:/windows", "c:/program files"} {
		if target == exact {
			return true
		}
	}
	return false
}

func shellSafetyFields(command string) []string {
	return strings.Fields(shellSafetyText(command))
}

func shellSafetyText(command string) string {
	command = strings.ToLower(command)
	return strings.NewReplacer(
		"\\", "/",
		"\n", " ",
		"\t", " ",
		";", " ",
		"&", " ",
		"|", " ",
		"(", " ",
		")", " ",
		"\"", "",
		"'", "",
		"`", "",
	).Replace(command)
}

type boundedOutput struct {
	emit    func(string)
	Limit   int
	buf     []byte
	emitted int
	omitted int
}

func (b *boundedOutput) Write(p []byte) (int, error) {
	n := len(p)
	if keep := min(n, b.Limit-len(b.buf)); keep > 0 {
		b.buf = append(b.buf, p[:keep]...)
		if b.emit != nil {
			// A pipe read or the byte limit can split a UTF-8 rune.
			start := b.emitted
			for utf8.FullRune(b.buf[b.emitted:]) {
				_, size := utf8.DecodeRune(b.buf[b.emitted:])
				b.emitted += size
			}
			if b.emitted > start {
				b.emit(string(b.buf[start:b.emitted]))
			}
		}
		p = p[keep:]
	}
	// Once full, the last quarter is a ring of the most recent bytes.
	tail := b.buf[len(b.buf)-len(b.buf)/4:]
	for len(p) > 0 && len(tail) > 0 {
		written := copy(tail[b.omitted%len(tail):], p)
		b.omitted += written
		p = p[written:]
	}
	b.omitted += len(p)
	return n, nil
}

func (b *boundedOutput) Len() int {
	return len(b.buf) + b.omitted
}

func (b *boundedOutput) String(label string) string {
	if b.omitted == 0 {
		return validText(b.buf)
	}
	head := b.buf
	var tail []byte
	if len(head) >= 4 {
		head = head[:len(head)-len(head)/4]
		ring := b.buf[len(head):]
		start := b.omitted % len(ring)
		tail = append(tail, ring[start:]...)
		tail = append(tail, ring[:start]...)
		for len(tail) > 0 && !utf8.RuneStart(tail[0]) {
			tail = tail[1:]
		}
	}
	head = trimPartialRune(head)
	omitted := b.Len() - len(head) - len(tail)
	return validText(head) + agent.TruncMarker(label, len(head), len(tail), omitted, len(tail) > 0, "") + validText(tail)
}

// validText keeps the output around bytes that are not UTF-8.
func validText(p []byte) string {
	return strings.ToValidUTF8(string(p), string(utf8.RuneError))
}

// trimPartialRune drops a rune cut off at the end of p.
func trimPartialRune(p []byte) []byte {
	for i := len(p) - 1; i >= max(0, len(p)-utf8.UTFMax); i-- {
		if utf8.RuneStart(p[i]) {
			if !utf8.FullRune(p[i:]) {
				return p[:i]
			}
			break
		}
	}
	return p
}
