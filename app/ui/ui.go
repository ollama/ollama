//go:build windows || darwin

// Package ui is everything the app's page can do and hear. The page sends
// operations, a name and JSON arguments, through the window's message
// handler; Server.Handle runs each one. Go tells the page what changed with
// numbered events. Each chat runs on Ollama's agent; the app's database
// keeps them.
package ui

//go:generate npm --prefix ./app run build

import (
	"bytes"
	"cmp"
	"context"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"os/user"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/version"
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
	// SaveFile asks the person where to save a file, called name unless they
	// call it something else. It returns "" if they cancel.
	SaveFile func(name string) (string, error)
	// Appearance has the window light or dark, or with "", as the computer is.
	Appearance func(look string)
	// RestartServer starts the Ollama server again, for the settings it
	// reads only when it starts.
	RestartServer func()
	// AutoUpdate turns downloading updates on or off.
	AutoUpdate func(on bool)
	// LoginItem controls starting Ollama in the background at login.
	LoginItem LoginItem
	// Update installs the update that's downloaded, and starts the app
	// again.
	Update func() error
	// Notify tells the person something, unless they're looking at the
	// window.
	Notify func(Notice)
	// Reveal shows a file or folder where the computer keeps it.
	Reveal func(path string) error
	// OpenLicenses opens the notices shipped with this copy of the app.
	OpenLicenses func() error
	// Awake keeps the computer from going to sleep by itself, or lets it.
	Awake func(on bool)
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

	// naming has chats named one at a time.
	naming sync.Mutex

	// Page calls run concurrently. Each settings change reads and replaces
	// the same row, then applies it to the chats and host in that order.
	settingsMu sync.Mutex

	mu sync.Mutex
	// page is the page the app asked to show, until the page asks.
	page string
	// update is set once an update is ready to install.
	update    *Update
	updateSeq uint64
	// signedOut is set while ollama.com last said the person isn't signed
	// in, as the page last asked.
	signedOut atomic.Bool
	// fits is Server.room, once it's known.
	fits atomic.Pointer[catalog.Room]
	// plan is the person's plan on ollama.com as last heard. A new one may
	// come with the web.
	plan string
	// pulls are the models downloading.
	pulls map[string]*pull
	// chosen are the files the person chose to add, by their paths.
	chosen map[string]bool
}

// New starts the chats with the saved prefs.
func New(ctx context.Context, client *api.Client, st *store.Store, host Host) (*Server, error) {
	s := &Server{Client: client, Events: &Events{}, Store: st, Host: host, history: newHistory(st), pulls: map[string]*pull{}, chosen: map[string]bool{}}
	if u, err := user.Current(); err == nil {
		// An account may have only a username, which isn't what to call someone.
		if name := strings.TrimSpace(u.Name); !strings.EqualFold(name, u.Username) {
			s.name = name
		}
		s.first, _, _ = strings.Cut(s.name, " ")
	}
	// Chats search the web while cloud is on: it goes through ollama.com.
	web := func() bool {
		disabled, _, err := st.CloudStatus()
		return err == nil && !disabled
	}
	s.chats = newChats(s.Events, s.history.changed, client, web)
	s.chats.prefs = s.saved()
	s.chats.ended = s.nameChat
	s.chats.fetch = s.fetch
	s.chats.signedOut = s.signedOut.Load
	if host.Notify != nil {
		s.chats.tell = host.Notify
	}
	s.chats.awake = host.Awake
	if host.Appearance != nil {
		host.Appearance(s.saved().Appearance)
	}
	if err := s.setupLoginItem(); err != nil {
		slog.Warn("unable to set up startup at login", "error", err)
	}
	s.history.chats = s.chats
	return s, nil
}

// Handle runs one operation with its JSON arguments. It's the only way the
// page changes anything.
func (s *Server) Handle(ctx context.Context, op string, args json.RawMessage) (any, error) {
	var a struct {
		ID    string `json:"id"`
		Text  string `json:"text"`
		Title string `json:"title"`
		Block string `json:"block"`
		Allow bool   `json:"allow"`
		// Item is a message the model hasn't got to yet.
		Item   string `json:"item"`
		Folder string `json:"folder"`
		Path   string `json:"path"`
		// Pinned and Archived mark a chat.
		Pinned   bool `json:"pinned"`
		Archived bool `json:"archived"`
		// Incognito starts a chat that isn't kept.
		Incognito bool `json:"incognito"`
		// Worktree has a new chat work in a worktree of its own.
		Worktree bool   `json:"worktree"`
		Always   bool   `json:"always"`
		Model    string `json:"model"`
		Effort   string `json:"effort"`
		Mode     string `json:"mode"`
		// Look has the account looked up with the cloud off too, as the person
		// is looking at it.
		Look bool `json:"look"`
		// Prefs are those to change.
		Prefs   json.RawMessage `json:"prefs"`
		Ollama  json.RawMessage `json:"ollama"`
		Enabled *bool           `json:"enabled"`
		// API is whose API to write a request for.
		API string `json:"api"`
		// N is which of a message's files.
		N int `json:"n"`
		// Files come with a message.
		Files []upload `json:"files"`
		// Language is the person's.
		Language string `json:"language"`
	}
	if err := decode(args, &a); err != nil {
		return nil, err
	}

	switch op {
	case "app.state":
		if a.Language != "" {
			personLanguage.Store(a.Language)
		}
		return s.state(ctx), nil
	case "apps.list":
		return launched(), nil
	case "chat.list":
		return s.list(), nil
	case "chat.search":
		return s.find(a.Text)
	case "chat.new":
		return s.newChat(ctx, a.Incognito)
	case "chat.open":
		return s.open(a.ID)
	case "chat.send":
		return nil, s.send(ctx, a.ID, a.Text, a.Files, a.Model, a.Effort)
	case "files.pick":
		return s.pickFiles()
	case "files.picture":
		return s.picture(a.ID, a.Block, a.N, a.Path)
	case "chat.mode":
		return nil, s.chats.setMode(a.ID, a.Mode)
	case "chat.approve":
		return nil, s.chats.approve(a.ID, a.Block, a.Allow, a.Always)
	case "chat.stop":
		// What the model hadn't got to goes back to the message box.
		back := s.chats.takeBack(a.ID, "")
		return back, s.chats.stop(a.ID)
	case "chat.unqueue":
		return s.chats.takeBack(a.ID, a.Item), nil
	case "chat.edit":
		return nil, s.edit(ctx, a.ID, a.Block, a.Text, a.Model, a.Effort)
	case "chat.compact":
		p, err := s.messagePrefs(ctx, a.ID, a.Model, a.Effort)
		if err != nil {
			return nil, err
		}
		return nil, s.chats.compact(a.ID, p)
	case "skills.list":
		return skills(s.folderOf(a.ID)), nil
	case "skills.import":
		return importSkills(a.Text)
	case "files.find":
		return findFiles(ctx, s.folderOf(a.ID), a.Text), nil
	case "chat.changes":
		return s.chats.changesIn(ctx, a.ID)
	case "command.stop", "command.background":
		return nil, s.chats.command(a.ID, a.Block, op == "command.stop")
	case "chat.skipWeb":
		s.chats.skipWeb(a.ID, true)
		return nil, nil
	case "chat.look":
		s.chats.lookAt(a.ID)
		return nil, nil
	case "chat.folder":
		return nil, s.setFolder(a.ID, a.Folder)
	case "chat.worktree":
		return nil, s.chats.setWorktree(ctx, a.ID, a.Worktree)
	case "folder.reveal":
		return nil, s.reveal(a.ID, a.Path)
	case "chat.rename":
		t := strings.TrimSpace(a.Title)
		if t == "" {
			return nil, errors.New("the title is empty")
		}
		if _, err := s.open(a.ID); err != nil {
			return nil, err
		}
		s.chats.rename(a.ID, t, "")
		return nil, nil
	case "chat.export":
		return s.export(a.ID)
	case "chat.request":
		if _, err := s.open(a.ID); err != nil {
			return nil, err
		}
		req, err := s.chats.request(ctx, a.ID, a.Block, s.prefs(ctx))
		if err != nil {
			return nil, err
		}
		return codeFor(req, a.API)
	case "chat.mark":
		if _, err := s.open(a.ID); err != nil {
			return nil, err
		}
		return nil, s.chats.mark(a.ID, a.Pinned, a.Archived)
	case "chat.delete":
		return nil, s.remove(ctx, a.ID)
	case "chat.forget":
		if v := s.chats.takeDeleted(a.ID); v != nil {
			s.removeWorktree(ctx, v)
		}
		return nil, nil
	case "chat.restore":
		if err := s.restore(ctx, a.ID); err != nil {
			return nil, err
		}
		return s.chats.takeBack(a.ID, ""), nil
	case "prefs.set":
		if err := s.setPrefs(a.Prefs); err != nil {
			return nil, err
		}
		return s.state(ctx), nil
	case "ollama.get":
		return s.ollama(ctx)
	case "ollama.set":
		if len(a.Ollama) == 0 || string(a.Ollama) == "null" {
			return nil, errors.New("no settings")
		}
		if err := s.setOllama(a.Ollama); err != nil {
			return nil, err
		}
		return s.ollama(ctx)
	case "ollama.reset":
		if err := s.setOllama(nil); err != nil {
			return nil, err
		}
		return s.ollama(ctx)
	case "startup.set":
		if s.Host.LoginItem == nil || a.Enabled == nil {
			return nil, errors.New("can't change startup at login")
		}
		// A reset also writes the login item.
		s.settingsMu.Lock()
		defer s.settingsMu.Unlock()
		if err := s.setStartAtLogin(*a.Enabled); err != nil {
			return nil, err
		}
		fallthrough
	case "startup.get":
		if s.Host.LoginItem == nil {
			return nil, nil
		}
		return s.Host.LoginItem.Status()
	case "folder.pick":
		if s.Host.PickFolder == nil {
			return nil, errors.New("type the folder's path")
		}
		path, err := s.Host.PickFolder(a.Title)
		return map[string]string{"path": path}, err
	case "onboarding.finish":
		return nil, s.finishOnboarding()
	case "app.licenses":
		if s.Host.OpenLicenses == nil {
			return nil, errors.New("license file unavailable")
		}
		return nil, s.Host.OpenLicenses()
	case "app.update":
		if s.Host.Update == nil {
			return nil, errors.New("there's no update to install")
		}
		return nil, s.Host.Update()
	case "model.list":
		return s.models(ctx)
	case "model.here":
		return s.modelsHere(ctx)
	case "model.delete":
		return nil, s.Client.Delete(ctx, &api.DeleteRequest{Model: a.Model})
	case "model.find":
		return s.lookUp(ctx, a.Text)
	case "model.efforts":
		e := efforts(ctx, s.Client, a.Model)
		if fallback := e.choice("", s.saved().thinkEnabled); fallback != "" {
			e.Default = fallback
		}
		e.Auto = s.auto(ctx, a.Model)
		return e, nil
	case "chat.usage":
		o, err := s.ollama(ctx)
		if err != nil {
			return nil, err
		}
		return s.chats.usage(ctx, a.ID, a.Model, cmp.Or(o.ContextLength, o.DefaultContextLength)), nil
	case "model.warm":
		go s.warm(a.Model)
		return nil, nil
	case "model.pull":
		s.pull(a.Model, false)
		return nil, nil
	case "model.newer":
		return map[string]bool{"newer": newer(ctx, a.Model)}, nil
	case "account":
		if off, _, _ := s.Store.CloudStatus(); off && !a.Look {
			return nil, errors.New("the cloud is off")
		}
		a := account(ctx, s.Client)
		s.signedOut.Store(a.SigninURL != "")
		if a.Plan != "" {
			s.mu.Lock()
			changed := s.plan != "" && s.plan != a.Plan
			s.plan = a.Plan
			s.mu.Unlock()
			if changed {
				s.chats.skipWeb("", false)
			}
		}
		return a, nil
	case "account.signout":
		err := s.Client.Signout(ctx)
		if err == nil {
			s.signedOut.Store(true)
		}
		return nil, err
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
	open := s.chats.open()
	list := s.history.list()
	if len(open) > 0 {
		// History has one row per chat. Keep the open copy of any chat in both.
		ids := make(map[string]bool, len(open))
		for _, c := range open {
			ids[c.ID] = true
		}
		list = slices.DeleteFunc(list, func(c Summary) bool { return ids[c.ID] })
		list = append(open, list...)
	}
	list = slices.DeleteFunc(list, func(c Summary) bool { return c.Empty })
	slices.SortFunc(list, func(a, b Summary) int { return b.Updated.Compare(a.Updated) })
	if list == nil {
		list = []Summary{}
	}
	return list
}

// find finds the chats where some text was said, and the line around it.
func (s *Server) find(text string) ([]store.Found, error) {
	text = strings.TrimSpace(text)
	if text == "" {
		return []store.Found{}, nil
	}
	found, err := s.Store.SearchChats(text)
	marks := strings.NewReplacer("`", "", "**", "", "\n#", "\n", "\n- ", "\n")
	for i := range found {
		found[i].Text = strings.Join(strings.Fields(marks.Replace(strings.ToValidUTF8(found[i].Text, ""))), " ")
	}
	return found, err
}

// newChat returns a chat with no messages yet, starting one if there
// isn't one, in Ollama's own folder. An incognito chat is never kept and isn't listed.
func (s *Server) newChat(ctx context.Context, incognito bool) (Summary, error) {
	if c, ok := s.chats.reuseEmpty(incognito); ok {
		return c, nil
	}
	return s.chats.create(s.prefs(ctx), incognito)
}

// setFolder changes the folder a chat works in.
func (s *Server) setFolder(id, folder string) error {
	if folder != ownFolder() && (!isFolder(folder) || !filepath.IsAbs(folder)) {
		return fmt.Errorf("%s isn't a folder", cmp.Or(folder, "That"))
	}
	if _, err := s.open(id); err != nil {
		return err
	}
	return s.chats.setFolder(id, folder)
}

// reveal shows a chat's folder, or a file in it, where the computer keeps
// it.
func (s *Server) reveal(id, path string) error {
	if s.Host.Reveal == nil {
		return errors.New("this app can't show folders")
	}
	c, ok := s.chats.summary(id)
	if !ok || c.Folder == "" {
		return errors.New("this chat has no folder")
	}
	if path != "" && !filepath.IsLocal(filepath.FromSlash(path)) {
		return fmt.Errorf("%s isn't in the folder", path)
	}
	if c.Folder == ownFolder() {
		os.MkdirAll(c.Folder, 0o755)
	}
	path = filepath.Join(c.Folder, filepath.FromSlash(path))
	if _, err := os.Stat(path); err != nil {
		return fmt.Errorf("couldn't find %s", filepath.Base(path))
	}
	return s.Host.Reveal(path)
}

// branch is the Git branch a folder is on, or "" if it isn't in a
// repository. It reads Git's own files: running git asks a Mac without it
// to install it.
func branch(dir string) string {
	if !filepath.IsAbs(dir) {
		return ""
	}
	for {
		git := filepath.Join(dir, ".git")
		if info, err := os.Stat(git); err == nil {
			if !info.IsDir() {
				// A worktree's .git says where its files are.
				data, _ := os.ReadFile(git)
				to := strings.TrimSpace(strings.TrimPrefix(string(data), "gitdir:"))
				if git = to; !filepath.IsAbs(to) {
					git = filepath.Join(dir, to)
				}
			}
			head, _ := os.ReadFile(filepath.Join(git, "HEAD"))
			at := strings.TrimSpace(string(head))
			if name, ok := strings.CutPrefix(at, "ref: refs/heads/"); ok {
				return name
			}
			return at[:min(len(at), 7)]
		}
		up := filepath.Dir(dir)
		if up == dir {
			return ""
		}
		dir = up
	}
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

// remove deletes a chat, and holds on to it in case the person wants it
// back. An incognito chat was never kept, and is gone.
func (s *Server) remove(ctx context.Context, id string) error {
	if _, err := s.open(id); err != nil {
		return err
	}
	v := s.chats.remove(id)
	if v == nil {
		return nil
	}
	if v.incognito {
		s.removeWorktree(ctx, v)
		return nil
	}
	if err := s.history.remove(id); err != nil {
		return errors.Join(err, s.chats.restore(ctx, v))
	}
	s.chats.rememberDeleted(v)
	return nil
}

// restore brings back a deleted chat while the page offers Undo.
func (s *Server) restore(ctx context.Context, id string) error {
	v := s.chats.takeDeleted(id)
	if v == nil {
		return fmt.Errorf("no deleted chat %q", id)
	}
	err := s.chats.restore(ctx, v)
	if err != nil {
		s.chats.rememberDeleted(v)
	}
	return err
}

// warm loads the model new messages go to, if it runs here, so the first
// reply starts sooner. The page asks once the person starts typing.
func (s *Server) warm(model string) {
	if model == "" || catalog.IsCloud(model) {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	if err := s.Client.Chat(ctx, &api.ChatRequest{Model: model}, func(api.ChatResponse) error { return nil }); err != nil {
		slog.Debug("couldn't load the model early", "model", model, "error", err)
	}
}

// messagePrefs uses the model picked for this message, or the chat's own
// model. Another chat may have changed the default for new chats.
func (s *Server) messagePrefs(ctx context.Context, id, model, effort string) (Prefs, error) {
	snap, err := s.open(id)
	if err != nil {
		return Prefs{}, err
	}
	if model == "" {
		model, effort = snap.Chat.Model, snap.Chat.Effort
	}
	if model == "" {
		return Prefs{}, errors.New("choose a model for this chat")
	}
	if s.cloudOff(model) {
		// It may be starting again for that, before it can say what's here.
		awaitOllama(ctx, s.Client)
		p := s.prefs(ctx)
		if catalog.IsCloud(p.Model) {
			return Prefs{}, errors.New("choose a local model for this chat")
		}
		return p, nil
	}
	p := s.saved()
	p.Model, p.Effort = model, effort
	return p, nil
}

// send sends a message in a chat, with its files. A chat from history
// carries on with what was said in it.
func (s *Server) send(ctx context.Context, id, text string, files []upload, model, effort string) error {
	p, err := s.messagePrefs(ctx, id, model, effort)
	if err != nil {
		return err
	}
	attached, err := s.attach(p.Agent, files)
	if err != nil {
		return err
	}
	return s.chats.send(id, message{text, attached}, p)
}

// folderOf is the folder a chat works in.
func (s *Server) folderOf(id string) string {
	c, _ := s.chats.summary(id)
	return cmp.Or(c.Folder, ownFolder())
}

// edit changes a message, with the files it came with, and has the chat
// carry on from there.
func (s *Server) edit(ctx context.Context, id, block, text, model, effort string) error {
	p, err := s.messagePrefs(ctx, id, model, effort)
	if err != nil {
		return err
	}
	files, err := s.chats.sentFiles(id, block)
	if err != nil {
		return err
	}
	return s.chats.edit(ctx, id, block, message{text, files}, p)
}

// State is what the page needs besides the chats: who the person is, the
// prefs, whether onboarding is done, the page to show, and what the app
// around the page can do.
type State struct {
	User     User  `json:"user"`
	Prefs    Prefs `json:"prefs"`
	CloudOff bool  `json:"cloudOff,omitempty"`
	// Folder is where new chats work.
	Folder     string  `json:"folder"`
	Onboarding bool    `json:"onboarding"`
	Page       string  `json:"page"`
	Host       Can     `json:"host"`
	Update     *Update `json:"update,omitempty"`
	UpdateSeq  uint64  `json:"updateSeq"`
}

// Update is ready to install. Its version can be unknown at startup, until
// the updater checks again.
type Update struct {
	Current    string `json:"current"`
	Version    string `json:"version"`
	Installing bool   `json:"installing,omitempty"`
}

type User struct {
	Name      string `json:"name"`
	FirstName string `json:"firstName"`
	// Home is their home folder, which the page shows as ~.
	Home string `json:"home"`
}

// Can says what the app around the page can do.
type Can struct {
	Folders bool `json:"folders"`
	Files   bool `json:"files"`
	Updates bool `json:"updates"`
	Reveal  bool `json:"reveal"`
}

func (s *Server) state(ctx context.Context) State {
	p := s.prefs(ctx)
	off, _, _ := s.Store.CloudStatus()
	home, _ := os.UserHomeDir()
	s.mu.Lock()
	defer s.mu.Unlock()
	page := s.page
	s.page = ""
	return State{
		User:       User{Name: s.name, FirstName: s.first, Home: home},
		Prefs:      p,
		CloudOff:   off,
		Folder:     ownFolder(),
		Onboarding: s.onboarding(),
		Page:       page,
		Host:       Can{Folders: s.Host.PickFolder != nil, Files: s.Host.PickFiles != nil, Updates: s.Host.AutoUpdate != nil, Reveal: s.Host.Reveal != nil},
		Update:     s.update,
		UpdateSeq:  s.updateSeq,
	}
}

// Show asks the page to show a page: a chat by its ID as in chat/ID, new,
// incognito, settings or apps.
func (s *Server) Show(page string) {
	s.mu.Lock()
	s.page = page
	s.mu.Unlock()
	s.Events.Emit("app.show", map[string]any{"page": page})
}

type UpdateState string

const (
	UpdateNone       UpdateState = ""
	UpdateReady      UpdateState = "ready"
	UpdateInstalling UpdateState = "installing"
)

// SetUpdate keeps a newly opened page in sync with the tray during installation.
func (s *Server) SetUpdate(state UpdateState, ver string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if state == UpdateNone {
		s.update = nil
	} else {
		if ver == "" && s.update != nil {
			ver = s.update.Version
		}
		s.update = &Update{
			Current: version.Version, Version: strings.TrimPrefix(ver, "v"),
			Installing: state == UpdateInstalling,
		}
	}
	s.updateSeq = s.Events.Emit("app.update", map[string]any{"update": s.update})
}

// pull is a model as it downloads.
type pull struct {
	// size is how big it is, as far as is known.
	size int64
	// done is closed once it's here, or err says why it isn't.
	done chan struct{}
	err  error
	stop context.CancelFunc
	// waits is how many messages wait for it. One that was asked for by
	// itself, as on the Models page, goes on without them.
	waits int
	asked bool
}

// downloadError is why a model a message is for couldn't be downloaded.
type downloadError string

func (e downloadError) Error() string { return string(e) }

// pull starts downloading a model, unless it already is, for a message or by
// itself.
func (s *Server) pull(name string, message bool) *pull {
	s.mu.Lock()
	defer s.mu.Unlock()
	p := s.pulls[name]
	if p == nil {
		ctx, stop := context.WithCancel(context.Background())
		p = &pull{done: make(chan struct{}), stop: stop}
		s.pulls[name] = p
		go s.download(ctx, name, p)
	}
	if message {
		p.waits++
	} else {
		p.asked = true
	}
	return p
}

// fetch downloads a model that a message is for, and waits for it. Once the
// message doesn't, the download stops if only messages needed it. What there is
// of it is kept, for the next time.
func (s *Server) fetch(ctx context.Context, name string) error {
	p := s.pull(name, true)
	select {
	case <-p.done:
		return p.err
	case <-ctx.Done():
	}
	s.mu.Lock()
	p.waits--
	last := p.waits == 0 && !p.asked && s.pulls[name] == p
	if last {
		delete(s.pulls, name)
	}
	s.mu.Unlock()
	if last {
		p.stop()
		s.Events.Emit("model.pull", map[string]any{"model": name, "done": true})
	}
	return ctx.Err()
}

// download downloads a model, telling the page how far it got.
func (s *Server) download(ctx context.Context, name string, p *pull) {
	defer p.stop()
	// Its parts are named only as they begin, so all of it is asked for first.
	size := downloadSize(name)
	done := map[string]int64{}
	total := map[string]int64{}
	tell := func(fields map[string]any) {
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.pulls[name] == p {
			fields["model"] = name
			s.Events.Emit("model.pull", fields)
		}
	}
	err := s.Client.Pull(ctx, &api.PullRequest{Model: name}, func(r api.ProgressResponse) error {
		if r.Digest != "" {
			done[r.Digest], total[r.Digest] = r.Completed, r.Total
		}
		var c, t int64
		for d := range total {
			c, t = c+done[d], t+total[d]
		}
		s.mu.Lock()
		p.size = max(t, size)
		s.mu.Unlock()
		tell(map[string]any{"completed": c, "total": max(t, size)})
		return nil
	})
	fields := map[string]any{"done": true}
	if err != nil {
		why := pullError(err.Error())
		p.err, fields["error"] = downloadError(sentence(why)), why
	}
	tell(fields)
	s.mu.Lock()
	if s.pulls[name] == p {
		delete(s.pulls, name)
	}
	s.mu.Unlock()
	close(p.done)
}

// sentence is a reason as a sentence of its own.
func sentence(s string) string {
	return strings.TrimSuffix(capital(s), ".") + "."
}

// pullError is why a download stopped, in plain words if it's something the
// person can do something about.
func pullError(text string) string {
	// Stopped is what a chat with a model here calls an answer cut short.
	if p := catalog.ProblemOf(text); p != nil && (p.Kind == "offline" || p.Kind == "stopped") {
		return "check your internet connection"
	}
	if strings.Contains(text, "no space left") || strings.Contains(text, "not enough space") {
		return "there isn't enough disk space"
	}
	if strings.Contains(text, "file does not exist") {
		return "there's no model by that name"
	}
	if strings.Contains(text, "newer version of Ollama") {
		return "it needs a newer version of Ollama"
	}
	return text
}

// Close stops every chat, and saves what's left.
func (s *Server) Close() {
	s.chats.close()
	// Quit can be the first attempt to save a chat. Give a temporarily
	// locked database one more chance, just as for a failed autosave.
	if !s.history.flush() {
		s.history.flush()
	}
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
