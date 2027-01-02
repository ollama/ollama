//go:build windows || darwin

package ui

import (
	"context"
	"errors"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
)

// commandTool is the agent's shell tool. What a command prints shows in the chat
// as it runs, and the person can stop it without stopping the reply.
type commandTool struct {
	tools.Bash
	cs *chats
	v  *view
}

// job is a command that's running.
type job struct {
	stop    context.CancelFunc
	stopped bool
	// output is the latest of what it printed, and showing says that's
	// about to show.
	output  string
	showing bool
}

func (c *commandTool) Execute(ctx context.Context, tc agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	cs, v := c.cs, c.v
	command, _ := args["command"].(string)
	run, cancel := context.WithCancel(ctx)
	defer cancel()
	j := &job{stop: cancel}
	cs.mu.Lock()
	block := v.calls[tc.ToolCallID]
	if v.jobs == nil {
		v.jobs = make(map[string]*job)
	}
	v.jobs[block] = j
	// How long it's run is from now, not from when it asked.
	if b := v.block(block); b != nil {
		b.Time = time.Now().UnixMilli()
		cs.emit(v, b)
	}
	cs.mu.Unlock()

	// One that ran without asking runs as one that can only look.
	if look, ok := looking(run, command, tc.WorkingDir); ok {
		args = maps.Clone(args)
		args["command"] = look
	}
	r, err := c.Bash.Execute(run, tc, args)
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if j.stopped {
		return agent.ToolResult{Content: strings.TrimSpace(r.Content + "\n\n[The user stopped this command.]")}, nil
	}
	return r, err
}

// RequiresApproval asks before a command, unless it only looks around the
// chat's folder.
func (c *commandTool) RequiresApproval(args map[string]any, folder string) bool {
	command, _ := args["command"].(string)
	_, ok := looking(context.Background(), command, folder)
	return !ok
}

// stopCommand stops a chat's command. Its reply goes on.
func (cs *chats) stopCommand(id, block string) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	var j *job
	if v := cs.views[id]; v != nil {
		j = v.jobs[block]
	}
	if j == nil {
		return errors.New("that command isn't running")
	}
	j.stopped = true
	j.stop()
	return nil
}

// maxOutput is how much of a running command's latest output shows.
const maxOutput = 16 << 10

// output shows what a running command writes, as it does, ten times a
// second at most. The lock is held.
func (cs *chats) output(v *view, block, text string) {
	j := v.jobs[block]
	if j == nil {
		return
	}
	j.output += text
	if n := len(j.output) - maxOutput; n > 0 {
		j.output = j.output[n:]
		if _, rest, ok := strings.Cut(j.output, "\n"); ok {
			j.output = rest
		}
	}
	if j.showing {
		return
	}
	j.showing = true
	time.AfterFunc(100*time.Millisecond, func() {
		cs.mu.Lock()
		defer cs.mu.Unlock()
		j.showing = false
		b := v.block(block)
		if cs.views[v.info.ID] != v || b == nil || b.State != "running" {
			return
		}
		b.Output = plain(strings.ToValidUTF8(j.output, ""))
		cs.events.Emit("chat.output", map[string]any{"id": v.info.ID, "block": b.ID, "output": b.Output})
	})
}

// Some commands only look around a folder, as reading a file in it does,
// so they don't ask first: they can't change anything, run anything else,
// or reach past the folder or into its secrets. Each has the arguments
// that would let it, which make it ask.
var lookers = map[string][]string{
	"ls": nil, "pwd": nil, "cat": nil, "head": nil, "tail": nil, "wc": nil,
	"find": {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls", "-L", "-follow"},
	// rg skips hidden and ignored files, unless it's told not to.
	"rg": {"--pre", "--hostname-bin", "--hidden", "--follow", "--search-zip", "--unrestricted", "--file", "-u", "-L", "-z", "-.", "-f"},
}

// gitLookers are the git commands that only look, and what each needs so that
// a repository can't have it run a program.
var gitLookers = map[string][]string{
	"status": {"--ignore-submodules=dirty"},
	"diff":   {"--no-ext-diff", "--no-textconv", "--ignore-submodules=dirty"},
	"log":    {"--no-ext-diff", "--no-textconv"},
	"show":   {"--no-ext-diff", "--no-textconv"},
}

var gitBanned = []string{"--output", "--ext-diff", "--textconv", "--show-signature", "--submodule", "--recurse-submodules"}

// looking is what to run in place of a command that only looks around a folder.
// It isn't ok if the command may do more. One for a shell to work out, with
// variables, pipes, globs and the like, may.
func looking(ctx context.Context, command, folder string) (run string, ok bool) {
	if runtime.GOOS == "windows" || folder == "" {
		return "", false
	}
	// In the home folder, or one it's in, looking around is reading
	// everything.
	if home, _ := os.UserHomeDir(); home != "" {
		if rel, err := filepath.Rel(folder, home); err == nil && filepath.IsLocal(rel) || rel == "." {
			return "", false
		}
	}
	words, ok := shellWords(command)
	if !ok || len(words) == 0 {
		return "", false
	}
	name, args := words[0], words[1:]
	banned, known := lookers[name]
	if name == "git" {
		if len(args) == 0 {
			return "", false
		}
		_, known = gitLookers[args[0]]
		banned, args = gitBanned, args[1:]
	}
	if !known {
		return "", false
	}
	for _, a := range args {
		if strings.HasPrefix(a, "/") || strings.Contains(a, "..") || strings.Contains(a, "=/") {
			return "", false
		}
		if strings.HasPrefix(a, "-") {
			if strings.Contains(a, "/") || slices.ContainsFunc(banned, func(b string) bool { return flagIs(a, b) }) ||
				// It goes by the start of a flag too, if only one starts so.
				name == "git" && slices.ContainsFunc(banned, func(b string) bool { return startsFlag(a, b) }) ||
				name == "rg" && strings.HasPrefix(a, "--no-ignore") {
				return "", false
			}
			continue
		}
		// What it names in the folder is read as the read tool reads it, and in
		// a commit, as one of the same name in the folder.
		if _, in, ok := strings.Cut(a, ":"); ok && name == "git" && private(in) {
			return "", false
		}
		_, err := os.Lstat(filepath.Join(folder, a))
		// The read tool takes relative file names, but "." names the
		// working folder itself. Check that folder by its absolute path.
		if a != "" && filepath.Clean(a) == "." && filepath.IsAbs(folder) {
			a = folder
		}
		if err == nil && (&tools.Read{}).RequiresApproval(map[string]any{"path": a}, folder) {
			return "", false
		}
		// What isn't there now may be by the time it runs.
		if err != nil && slices.Contains([]string{"cat", "head", "tail", "wc"}, name) && strings.Trim(a, "0123456789") != "" {
			return "", false
		}
	}

	var b strings.Builder
	switch name {
	case "git":
		if gitPath() == "" {
			return "", false
		}
		settings, err := gitSettings(ctx, folder)
		if err != nil {
			return "", false
		}
		b.WriteString(strings.Join(gitEnv, " ") + " " + quoted(gitPath()))
		if repo := repoOf(folder); repo != "" {
			b.WriteString(" " + quoted("--work-tree="+repo))
		}
		for _, s := range settings {
			b.WriteString(" -c " + quoted(s))
		}
		words = slices.Concat(words[1:2], gitLookers[words[1]], args)
	case "rg":
		// Its secrets are left out, whatever it's told to look in.
		var skip []string
		for _, n := range privateNames {
			skip = append(skip, "--iglob=!"+n)
		}
		for _, n := range privateFolders {
			skip = append(skip, "--iglob=!"+n+"/**")
		}
		b.WriteString("rg")
		end := slices.Index(args, "--")
		if end < 0 {
			end = len(args)
		}
		words = slices.Concat(args[:end], skip, args[end:])
	default:
		return command, true
	}
	for _, w := range words {
		b.WriteString(" " + quoted(w))
	}
	return b.String(), true
}

// quoted is a word a shell takes just as it is.
func quoted(word string) string {
	return "'" + strings.ReplaceAll(word, "'", `'\''`) + "'"
}

// flagIs says an argument is a flag: the same, a long one with its value,
// or one of a cluster of short ones.
func flagIs(arg, flag string) bool {
	if arg == flag || strings.HasPrefix(arg, flag+"=") {
		return true
	}
	if len(flag) == 2 && len(arg) > 2 && arg[1] != '-' {
		return strings.ContainsRune(arg[1:], rune(flag[1]))
	}
	return false
}

// startsFlag says an argument is the start of a long flag.
func startsFlag(arg, flag string) bool {
	arg, _, _ = strings.Cut(arg, "=")
	return len(arg) > 2 && strings.HasPrefix(flag, arg)
}

// shellWords splits a command into its words as a shell would, if it's
// plain enough to: quotes, but no variables, globs, pipes, redirects,
// escapes or anything else for the shell to work out.
func shellWords(command string) ([]string, bool) {
	var words []string
	var word strings.Builder
	var quote rune
	in := false
	for _, r := range strings.TrimSpace(command) {
		switch {
		case quote != 0:
			if r == quote {
				quote = 0
				continue
			}
			if strings.ContainsRune("$`\\!\n\r", r) {
				return nil, false
			}
			word.WriteRune(r)
		case r == '\'' || r == '"':
			quote, in = r, true
		case r == ' ' || r == '\t':
			if in {
				words = append(words, word.String())
				word.Reset()
				in = false
			}
		case strings.ContainsRune(";&|<>$`\\!(){}[]*?~#\n\r", r):
			return nil, false
		default:
			word.WriteRune(r)
			in = true
		}
	}
	if quote != 0 {
		return nil, false
	}
	if in {
		words = append(words, word.String())
	}
	return words, true
}
