//go:build windows || darwin

package ui

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
)

// eachFetch asks about every web page: opening one can send data in its
// address, so allowing one page doesn't allow the next.
type eachFetch struct {
	tools.WebFetch
	keeper
}

func (*eachFetch) ApprovalScopeIn(map[string]any, string) string { return "" }

func (f *eachFetch) Execute(ctx context.Context, tc agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	return f.reach(func() (agent.ToolResult, error) { return f.WebFetch.Execute(ctx, tc, args) })
}

// seenFetch is for chats that aren't in agent mode. It doesn't ask, and opens
// only addresses that are in the chat already, from the person or the web, so
// none can carry what else is in it.
type seenFetch struct {
	tools.WebFetch
	keeper
}

func (*seenFetch) RequiresApproval(map[string]any, string) bool { return false }

func (f *seenFetch) Execute(ctx context.Context, tc agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	if address, _ := args["url"].(string); !f.cs.seen(f.v, address) {
		return agent.ToolResult{}, errors.New("only addresses the user gave or a web search found can be opened. Search for it first")
	}
	return f.reach(func() (agent.ToolResult, error) { return f.WebFetch.Execute(ctx, tc, args) })
}

// seen says a web address is in what the person said or what came from the web.
func (cs *chats) seen(v *view, address string) bool {
	address, _, _ = strings.Cut(address, "#")
	_, address, _ = strings.Cut(address, "://")
	address = strings.TrimSuffix(strings.TrimPrefix(address, "www."), "/")
	if address == "" {
		return false
	}
	// Case doesn't matter in a host, as in GitHub.com, but it does after it.
	host := address
	if i := strings.IndexAny(address, "/?"); i >= 0 {
		host = address[:i]
	}
	said, err := regexp.Compile("(?i:" + regexp.QuoteMeta(host) + ")" + regexp.QuoteMeta(address[len(host):]))
	if err != nil {
		return false
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	return slices.ContainsFunc(v.blocks, func(b Block) bool {
		return b.Kind == "user" && said.MatchString(b.Text) ||
			strings.HasPrefix(b.Name, "web_") && b.State == "done" && said.MatchString(b.Output)
	})
}

// search searches without asking: the person turned web search on, and a
// search goes only to ollama.com. What it finds is read like any page.
type search struct {
	tools.WebSearch
	keeper
}

func (*search) RequiresApproval(map[string]any, string) bool { return false }

func (s *search) Execute(ctx context.Context, tc agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	return s.reach(func() (agent.ToolResult, error) { return s.WebSearch.Execute(ctx, tc, args) })
}

// webDown is all the model hears when the person's account can't use the web, as
// a card says the rest (webProblem).
const webDown = "the web isn't available right now. Don't try it again in this reply. Answer from what you know, and if that may be out of date, say so in a few words"

// reach calls the web, for someone who's signed in. Why the person's account was
// turned down is kept for the call's block.
func (k keeper) reach(call func() (agent.ToolResult, error)) (agent.ToolResult, error) {
	r, err := agent.ToolResult{}, errors.New("unauthorized")
	if !k.cs.signedOut() {
		r, err = call()
	}
	if err == nil || webProblem(err.Error()) == nil {
		return r, err
	}
	k.cs.mu.Lock()
	k.v.refused = err.Error()
	k.cs.mu.Unlock()
	return r, errors.New(webDown)
}

// skipWeb has a chat, or all of them, go on without the web, or with it again.
func (cs *chats) skipWeb(id string, skip bool) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	for _, v := range cs.views {
		if id == "" || v.info.ID == id {
			v.noWeb = skip
		}
	}
}

// webProblem is what's wrong with the person's account for using the web, if
// that's why a call to it failed.
func webProblem(text string) *Problem {
	p := catalog.ProblemOf(text)
	if p == nil || !slices.Contains([]string{"signin", "plan", "billing", "limit", "team"}, p.Kind) {
		return nil
	}
	n := p.Notice("web search")
	n.Title = capital(n.Title)
	if p.Kind == "signin" {
		n.Detail = "An account is free. Web search requires a plan or usage credits."
	}
	return &Problem{Kind: p.Kind, Notice: n}
}

// openFolder moves a chat to the folder the person wants the work in, which it
// makes if it isn't there. Files can be read and changed only in the chat's
// folder, and a new chat's is Ollama's own. Each move asks.
type openFolder struct {
	cs *chats
	v  *view
	t  *turn
}

const openFolderName = "open_folder"

func (*openFolder) Name() string { return openFolderName }

func (*openFolder) Description() string {
	return "Move this chat to another folder on the user's computer, making it if it isn't there. File tools work only inside the current folder, so when the user wants work done somewhere else, use this by itself first. Don't link or copy the folder instead."
}

func (o *openFolder) Schema() api.ToolFunction {
	props := api.NewToolPropertiesMap()
	props.Set("path", api.ToolProperty{Type: api.PropertyType{"string"}, Description: "The folder, as an absolute path or one starting with ~/."})
	return api.ToolFunction{
		Name: o.Name(), Description: o.Description(),
		Parameters: api.ToolFunctionParameters{Type: "object", Properties: props, Required: []string{"path"}},
	}
}

func (*openFolder) RequiresApproval(map[string]any, string) bool { return true }

func (*openFolder) ApprovalScopeIn(map[string]any, string) string { return "" }

func (o *openFolder) Execute(_ context.Context, tc agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	path, err := agent.RequiredStringArg(args, "path")
	if err != nil {
		return agent.ToolResult{}, err
	}
	folder, err := folderAt(path, tc.WorkingDir)
	if err != nil {
		return agent.ToolResult{}, err
	}
	// The person said yes to the folder they were shown, and a link can lead to
	// another. The harness works in the one it leads to.
	if real := leadsTo(folder); !strings.EqualFold(real, folder) {
		return agent.ToolResult{}, fmt.Errorf("%s is a link to %s. If that's where the user wants to work, open it instead", folder, real)
	}
	if err := os.MkdirAll(folder, 0o755); err != nil {
		return agent.ToolResult{}, err
	}
	o.cs.mu.Lock()
	defer o.cs.mu.Unlock()
	if o.v.info.Folder == folder {
		return agent.ToolResult{Content: "This chat works in " + folder + " already."}, nil
	}
	if o.v.turn == o.t {
		o.cs.move(o.v, folder)
		o.t.leave()
	}
	return agent.ToolResult{Content: "Now working in " + folder + ". Relative paths and commands start there. Calls made after this one in the same step didn't run."}, nil
}

var errPrivate = errors.New("chats can't work in a folder for keys or Git's own files")

// folderAt is the folder a path the model gave means. A whole disk or home
// folder is the person's to choose.
func folderAt(path, from string) (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	path = strings.TrimSpace(path)
	if rest, ok := strings.CutPrefix(path, "~"); ok && (rest == "" || rest[0] == '/' || rest[0] == filepath.Separator) {
		path = filepath.Join(home, rest)
	}
	if !filepath.IsAbs(path) {
		path = filepath.Join(cmp.Or(from, ownFolder()), path)
	}
	path = filepath.Clean(path)
	if up, err := filepath.Rel(path, home); err == nil && filepath.IsLocal(up) {
		return "", fmt.Errorf("%s is too much to work in at once: choose a folder in it, or ask the user to pick it as the chat's folder", path)
	}
	if private(path) {
		return "", errPrivate
	}
	if info, err := os.Stat(path); err == nil && !info.IsDir() {
		return "", fmt.Errorf("%s is a file, not a folder", path)
	}
	return path, nil
}
