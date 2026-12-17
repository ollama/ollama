//go:build windows || darwin

// Package ui is everything the app's page can do and hear. The page sends
// operations, a name and JSON arguments, through the window's message
// handler; Server.Handle runs each one. Go tells the page what changed with
// numbered events. Each chat runs on Ollama's agent; the app's database
// keeps them. AGENTS.md in this folder says how it fits together.
package ui

//go:generate npm --prefix ./app run build

import (
	"bytes"
	"context"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"os/user"
	"slices"
	"strings"
	"sync"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/store"
)

//go:embed all:app/dist
var dist embed.FS

// Page is the page's built files, which the window serves.
func Page() fs.FS {
	page, err := fs.Sub(dist, "app/dist")
	if err != nil {
		panic(err)
	}
	return page
}

// OllamaDotCom is ollama.com, or OLLAMA_DOT_COM_URL.
var OllamaDotCom = func() string {
	if url := os.Getenv("OLLAMA_DOT_COM_URL"); url != "" {
		return url
	}
	return "https://ollama.com"
}()

// Host is what the app around the page can do. A part it can't do is nil.
type Host struct {
	// PickFolder asks the person to choose a folder, titled title. It
	// returns "" if they cancel.
	PickFolder func(title string) (string, error)
	// PickFiles asks the person to choose files, titled title. It returns
	// none if they cancel.
	PickFiles func(title string) ([]string, error)
	// RestartServer starts the Ollama server again, for the settings it
	// reads only when it starts.
	RestartServer func()
	// AutoUpdate turns downloading updates on or off.
	AutoUpdate func(on bool)
	// Update installs the update that's downloaded, and starts the app
	// again.
	Update func() error
	// Apps connects apps on this computer, such as Claude, to Ollama.
	Apps Apps
}

// Server runs every operation the page can do.
type Server struct {
	Client *api.Client
	Events *Events
	Store  *store.Store
	Host   Host

	chats   *chats
	history *history
	// name is the person's, from this computer.
	name, first string

	// mainMu keeps two callers from starting a main chat each, and naming
	// keeps the main chat's topic named once at a time.
	mainMu sync.Mutex
	naming sync.Mutex

	mu sync.Mutex
	// page is the page the app asked to show, until the page asks.
	page string
	// update is set once an update is ready to install.
	update bool
}

// New starts the chats with the saved prefs.
func New(ctx context.Context, client *api.Client, st *store.Store, host Host) (*Server, error) {
	s := &Server{Client: client, Events: &Events{}, Store: st, Host: host, history: newHistory(st)}
	if u, err := user.Current(); err == nil {
		s.name = strings.TrimSpace(u.Name)
		if s.name == "" {
			s.name = u.Username
		}
		s.first, _, _ = strings.Cut(s.name, " ")
	}
	about := ""
	if s.name != "" {
		about = "The user's name is " + s.name + "."
	}
	// Chats search the web while cloud is on: it goes through ollama.com.
	web := func() bool {
		disabled, _, err := st.CloudStatus()
		return err == nil && !disabled
	}
	s.chats = newChats(s.Events, s.history.changed, client, about, web)
	s.chats.ended = s.retopic
	s.history.chats = s.chats
	return s, nil
}

// Handle runs one operation with its JSON arguments. It's the only way the
// page changes anything.
func (s *Server) Handle(ctx context.Context, op string, args json.RawMessage) (any, error) {
	if app, action, ok := strings.Cut(op, "."); ok && app == "apps" {
		return s.apps(ctx, action, args)
	}
	var a struct {
		ID    string `json:"id"`
		Text  string `json:"text"`
		Title string `json:"title"`
		Block string `json:"block"`
		Allow bool   `json:"allow"`
		// Incognito starts a chat that isn't kept.
		Incognito bool    `json:"incognito"`
		Always    bool    `json:"always"`
		Model     string  `json:"model"`
		Prefs     *Prefs  `json:"prefs"`
		Ollama    *Ollama `json:"ollama"`
		// Files come with a message.
		Files []upload `json:"files"`
	}
	if err := decode(args, &a); err != nil {
		return nil, err
	}

	switch op {
	case "app.state":
		return s.state(ctx), nil
	case "chat.list":
		return s.list(), nil
	case "chat.new":
		return s.newChat(ctx, a.Incognito)
	case "chat.open":
		return s.open(a.ID)
	case "chat.send":
		return nil, s.send(ctx, a.ID, a.Text, a.Files)
	case "files.pick":
		return s.pickFiles()
	case "chat.approve":
		return nil, s.chats.approve(a.ID, a.Block, a.Allow, a.Always)
	case "chat.stop":
		return nil, s.chats.stop(a.ID)
	case "chat.rename":
		t := strings.TrimSpace(a.Title)
		if t == "" {
			return nil, errors.New("the title is empty")
		}
		if _, err := s.open(a.ID); err != nil {
			return nil, err
		}
		s.chats.rename(a.ID, t)
		return nil, nil
	case "chat.delete":
		if a.ID == s.keptMain() {
			return nil, errMainChat
		}
		// An incognito chat was never kept.
		sum, open := s.chats.summary(a.ID)
		s.chats.remove(a.ID)
		if open && sum.Incognito {
			return nil, nil
		}
		return nil, s.history.remove(a.ID)
	case "prefs.set":
		if a.Prefs == nil {
			return nil, errors.New("no prefs")
		}
		if err := s.setPrefs(*a.Prefs); err != nil {
			return nil, err
		}
		return s.state(ctx), nil
	case "ollama.get":
		return s.ollama(ctx)
	case "ollama.set":
		if a.Ollama == nil {
			return nil, errors.New("no settings")
		}
		if err := s.setOllama(*a.Ollama); err != nil {
			return nil, err
		}
		return s.ollama(ctx)
	case "ollama.reset":
		if err := s.reset(ctx); err != nil {
			return nil, err
		}
		return s.ollama(ctx)
	case "folder.pick":
		if s.Host.PickFolder == nil {
			return nil, errors.New("type the folder's path")
		}
		path, err := s.Host.PickFolder(a.Title)
		return map[string]string{"path": path}, err
	case "onboarding.finish":
		return nil, s.finishOnboarding()
	case "app.update":
		if s.Host.Update == nil {
			return nil, errors.New("there's no update to install")
		}
		return nil, s.Host.Update()
	case "model.list":
		return models(ctx, s.Client)
	case "model.efforts":
		return efforts(ctx, s.Client, a.Model), nil
	case "model.pull":
		go s.pull(a.Model)
		return nil, nil
	case "account":
		return account(ctx, s.Client), nil
	case "account.signout":
		return nil, s.Client.Signout(ctx)
	case "page.log":
		// The page's own errors, so the app's log shows them.
		slog.Warn("page", "message", a.Text)
		return nil, nil
	}
	return nil, fmt.Errorf("unknown operation %q", op)
}

// list returns the chats, the latest first: the ones open here, and the
// rest of history.
func (s *Server) list() []Summary {
	list := s.chats.open()
	for _, c := range s.history.list() {
		if !slices.ContainsFunc(list, func(o Summary) bool { return o.ID == c.ID }) {
			list = append(list, c)
		}
	}
	// A new chat with nothing said yet isn't listed.
	list = slices.DeleteFunc(list, func(c Summary) bool { return c.Status == "" && c.Title == "New chat" })
	slices.SortFunc(list, func(a, b Summary) int { return b.Updated.Compare(a.Updated) })
	if list == nil {
		list = []Summary{}
	}
	return list
}

// newChat returns a chat with no messages yet, starting one if there
// isn't one. An incognito chat is never kept and isn't listed.
func (s *Server) newChat(ctx context.Context, incognito bool) (Summary, error) {
	if c, ok := s.chats.empty(incognito, s.keptMain()); ok {
		return c, nil
	}
	return s.chats.create(s.prefs(ctx), incognito)
}

// open returns a chat's snapshot, reading it from history if it isn't
// open here.
func (s *Server) open(id string) (Snapshot, error) {
	if snap, ok := s.chats.snapshot(id); ok {
		return snap, nil
	}
	c, blocks, messages, err := s.history.read(id)
	if err != nil {
		return Snapshot{}, err
	}
	s.chats.load(c, blocks, messages)
	snap, ok := s.chats.snapshot(id)
	if !ok {
		return Snapshot{}, fmt.Errorf("no chat %q", id)
	}
	return snap, nil
}

// send sends a message in a chat, with its files, and the prefs as they
// are now. A chat from history carries on with what was said in it.
func (s *Server) send(ctx context.Context, id, text string, files []upload) error {
	p := s.prefs(ctx)
	if _, err := s.open(id); err != nil {
		return err
	}
	m, err := s.attach(ctx, p.Model, files)
	if err != nil {
		return err
	}
	m.text = text
	return s.chats.send(ctx, id, m, p)
}

// State is what the page needs besides the chats: who the person is, the
// prefs, whether onboarding is done, the page to show, and what the app
// around the page can do.
type State struct {
	User  User  `json:"user"`
	Prefs Prefs `json:"prefs"`
	// Main is the main chat; every other chat is a side chat.
	Main       string `json:"main"`
	Onboarding bool   `json:"onboarding"`
	Page       string `json:"page"`
	Host       Can    `json:"host"`
	// Update says an update is ready to install.
	Update bool `json:"update"`
}

type User struct {
	Name      string `json:"name"`
	FirstName string `json:"firstName"`
}

// Can says what the app around the page can do.
type Can struct {
	Folders bool `json:"folders"`
	Files   bool `json:"files"`
	Apps    bool `json:"apps"`
	Updates bool `json:"updates"`
}

func (s *Server) state(ctx context.Context) State {
	p := s.prefs(ctx)
	main, err := s.mainChat(ctx)
	if err != nil {
		slog.Warn("couldn't start the main chat", "error", err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	page := s.page
	s.page = ""
	return State{
		User:       User{Name: s.name, FirstName: s.first},
		Prefs:      p,
		Main:       main,
		Onboarding: s.onboarding(),
		Page:       page,
		Host:       Can{Folders: s.Host.PickFolder != nil, Files: s.Host.PickFiles != nil, Apps: s.Host.Apps != nil, Updates: s.Host.AutoUpdate != nil},
		Update:     s.update,
	}
}

// Show asks the page to show a page: chat, new, incognito, settings or
// apps.
func (s *Server) Show(page string) {
	s.mu.Lock()
	s.page = page
	s.mu.Unlock()
	s.Events.Emit("app.show", map[string]any{"page": page})
}

// UpdateReady tells the page an update is ready to install.
func (s *Server) UpdateReady() {
	s.mu.Lock()
	s.update = true
	s.mu.Unlock()
	s.Events.Emit("app.update", map[string]any{"ready": true})
}

// pull downloads a model, telling the page how far it got.
func (s *Server) pull(name string) {
	done := map[string]int64{}
	total := map[string]int64{}
	err := s.Client.Pull(context.Background(), &api.PullRequest{Model: name}, func(p api.ProgressResponse) error {
		if p.Digest != "" {
			done[p.Digest], total[p.Digest] = p.Completed, p.Total
		}
		var c, t int64
		for d := range total {
			c, t = c+done[d], t+total[d]
		}
		s.Events.Emit("model.pull", map[string]any{"model": name, "completed": c, "total": t})
		return nil
	})
	fields := map[string]any{"model": name, "done": true}
	if err != nil {
		fields["error"] = err.Error()
	}
	s.Events.Emit("model.pull", fields)
}

// Close saves what's left and stops every chat.
func (s *Server) Close() {
	s.history.flush()
	s.chats.close()
}

func decode(args json.RawMessage, v any) error {
	if len(args) == 0 || string(args) == "null" {
		return nil
	}
	d := json.NewDecoder(bytes.NewReader(args))
	d.DisallowUnknownFields()
	if err := d.Decode(v); err != nil {
		return fmt.Errorf("invalid arguments: %w", err)
	}
	return nil
}
