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
	// Update installs the update that's downloaded, and starts the app
	// again.
	Update func() error
	// Apps connects apps on this computer, such as Claude, to Ollama.
	Apps Apps
	// Notify tells the person something, unless they're looking at the
	// window.
	Notify func(Notice)
	// Reveal shows a file or folder where the computer keeps it.
	Reveal func(path string) error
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

	mu sync.Mutex
	// page is the page the app asked to show, until the page asks.
	page string
	// update is set once an update is ready to install.
	update bool
	// signedOut is set while ollama.com last said the person isn't signed
	// in, as the page last asked.
	signedOut atomic.Bool
	// plan is the person's plan on ollama.com as last heard. A new one may
	// come with the web.
	plan string
	// deleted is the last chat deleted, until it can't be brought back.
	deleted *view
	// pulling is how big each model that's downloading is, as far as is known.
	pulling map[string]int64
	// chosen are the files the person chose to add, by their paths.
	chosen map[string]bool
}

// New starts the chats with the saved prefs.
func New(ctx context.Context, client *api.Client, st *store.Store, host Host) (*Server, error) {
	s := &Server{Client: client, Events: &Events{}, Store: st, Host: host, history: newHistory(st), pulling: map[string]int64{}, chosen: map[string]bool{}}
	if u, err := user.Current(); err == nil {
		// An account may have only a username, which isn't what to call someone.
		if name := strings.TrimSpace(u.Name); !strings.EqualFold(name, u.Username) {
			s.name = name
		}
		s.first, _, _ = strings.Cut(s.name, " ")
	}
	// Chats search the web while cloud is on and the person's signed in:
	// it goes through ollama.com.
	web := func() bool {
		disabled, _, err := st.CloudStatus()
		return err == nil && !disabled && !s.signedOut.Load()
	}
	s.chats = newChats(s.Events, s.history.changed, client, s.name, web)
	s.chats.ended = s.nameChat
	if host.Notify != nil {
		s.chats.tell = host.Notify
	}
	s.chats.awake = host.Awake
	if host.Appearance != nil {
		host.Appearance(s.saved().Appearance)
	}
	s.history.chats = s.chats
	go sweep(ctx, func() ([]string, error) {
		kept, err := st.Chats()
		var folders []string
		for _, c := range kept {
			folders = append(folders, c.Folder)
		}
		return folders, err
	})
	go s.carryOn(ctx)
	return s, nil
}

// carryOn has the chats that were working when the app last quit go on, once
// Ollama is up. One with a model in the cloud uses one here if the cloud is off.
func (s *Server) carryOn(ctx context.Context) {
	kept, _ := s.Store.Chats()
	kept = slices.DeleteFunc(kept, func(c store.Chat) bool { return !c.Cut })
	if len(kept) == 0 {
		return
	}
	for s.Client.Heartbeat(ctx) != nil {
		select {
		case <-ctx.Done():
			return
		case <-time.After(500 * time.Millisecond):
		}
	}
	for _, c := range kept {
		snap, err := s.open(c.ID)
		if err != nil {
			slog.Warn("couldn't carry on a chat", "chat", c.ID, "error", err)
			continue
		}
		p := s.prefs(ctx)
		off, _, _ := s.Store.CloudStatus()
		if m := snap.Chat.Model; m != "" && m != p.Model && !(off && catalog.IsCloud(m)) {
			p.Model, p.Effort = m, ""
		}
		s.chats.carryOn(c.ID, p)
	}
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
		// Item is a message the model hasn't got to yet.
		Item string `json:"item"`
		// Restore puts back the files changed since an edited message, and
		// Redo changes files again that were put back.
		Restore bool `json:"restore"`
		Redo    bool `json:"redo"`
		// Again sends a message as it was, to have it answered again.
		Again  bool   `json:"again"`
		Folder string `json:"folder"`
		Path   string `json:"path"`
		// Pinned and Archived mark a chat.
		Pinned   bool `json:"pinned"`
		Archived bool `json:"archived"`
		// Incognito starts a chat that isn't kept.
		Incognito bool `json:"incognito"`
		// Worktree has a new chat work in a worktree of its own.
		Worktree bool    `json:"worktree"`
		Always   bool    `json:"always"`
		Model    string  `json:"model"`
		Prefs    *Prefs  `json:"prefs"`
		Ollama   *Ollama `json:"ollama"`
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
	case "chat.list":
		return s.list(), nil
	case "chat.search":
		return s.find(a.Text)
	case "chat.new":
		return s.newChat(ctx, a.Incognito)
	case "chat.open":
		return s.open(a.ID)
	case "chat.send":
		return nil, s.send(ctx, a.ID, a.Text, a.Files)
	case "files.pick":
		return s.pickFiles()
	case "files.picture":
		return s.picture(a.ID, a.Block, a.N, a.Path)
	case "chat.approve":
		return nil, s.chats.approve(a.ID, a.Block, a.Allow, a.Always)
	case "chat.stop":
		// What the model hadn't got to goes back to the message box.
		back := s.chats.takeBack(a.ID, "")
		return back, s.chats.stop(a.ID)
	case "chat.unqueue":
		return s.chats.takeBack(a.ID, a.Item), nil
	case "chat.edit":
		return s.edit(ctx, a.ID, a.Block, a.Text, a.Restore, a.Again)
	case "chat.unedit":
		return nil, s.chats.unedit(ctx, a.ID)
	case "chat.since":
		return s.chats.since(a.ID, a.Block), nil
	case "chat.compact":
		if _, err := s.open(a.ID); err != nil {
			return nil, err
		}
		return nil, s.chats.compact(a.ID, s.prefs(ctx))
	case "skills.list":
		return skills(s.folderOf(a.ID)), nil
	case "skills.import":
		return importSkills(a.Text)
	case "files.find":
		return findFiles(ctx, s.folderOf(a.ID), a.Text), nil
	case "chat.changes":
		return s.chats.changesIn(ctx, a.ID, a.Block)
	case "command.stop", "command.background":
		return nil, s.chats.command(a.ID, a.Block, op == "command.stop")
	case "chat.skipWeb":
		s.chats.skipWeb(a.ID, true)
		return nil, nil
	case "chat.look":
		s.chats.lookAt(a.ID)
		return nil, nil
	case "chat.undo":
		return s.chats.undo(a.ID, a.Block, a.Redo)
	case "chat.folder":
		return nil, s.setFolder(a.ID, a.Folder)
	case "chat.worktree":
		return nil, s.chats.setWorktree(a.ID, a.Worktree)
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
		s.chats.rename(a.ID, t, true)
		return nil, nil
	case "chat.export":
		return s.export(a.ID)
	case "chat.mark":
		if _, err := s.open(a.ID); err != nil {
			return nil, err
		}
		return nil, s.chats.mark(a.ID, a.Pinned, a.Archived)
	case "chat.delete":
		return nil, s.remove(a.ID)
	case "chat.restore":
		return nil, s.restore(a.ID)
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
		return s.models(ctx)
	case "model.here":
		return s.modelsHere(ctx)
	case "model.delete":
		return nil, s.Client.Delete(ctx, &api.DeleteRequest{Model: a.Model})
	case "model.find":
		return s.lookUp(ctx, a.Text)
	case "model.efforts":
		e := efforts(ctx, s.Client, a.Model)
		e.Auto = s.auto(ctx, a.Model)
		return e, nil
	case "chat.usage":
		o, err := s.ollama(ctx)
		if err != nil {
			return nil, err
		}
		return s.chats.usage(ctx, a.ID, a.Model, cmp.Or(o.ContextLength, o.DefaultContextLength)), nil
	case "model.warm":
		go s.warm()
		return nil, nil
	case "model.pull":
		go s.pull(a.Model)
		return nil, nil
	case "model.newer":
		return map[string]bool{"newer": newer(ctx, a.Model)}, nil
	case "account":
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
	if c, ok := s.chats.empty(incognito); ok {
		c.Folder = ownFolder()
		return c, s.chats.setFolder(c.ID, c.Folder)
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
		return fmt.Errorf("%s isn't there anymore", filepath.Base(path))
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
	c, blocks, messages, changes, err := s.history.read(id)
	if err != nil {
		return Snapshot{}, err
	}
	s.chats.load(c, blocks, messages, changes)
	snap, ok := s.chats.snapshot(id)
	if !ok {
		return Snapshot{}, fmt.Errorf("no chat %q", id)
	}
	return snap, nil
}

// remove deletes a chat, and holds on to it in case the person wants it
// back. An incognito chat was never kept, and is gone.
func (s *Server) remove(id string) error {
	if _, err := s.open(id); err != nil {
		return err
	}
	v := s.chats.remove(id)
	if v == nil || v.incognito {
		return nil
	}
	s.mu.Lock()
	s.deleted = v
	s.mu.Unlock()
	return s.history.remove(id)
}

// restore brings back the last chat deleted.
func (s *Server) restore(id string) error {
	s.mu.Lock()
	v := s.deleted
	s.deleted = nil
	s.mu.Unlock()
	if v == nil || v.info.ID != id {
		return fmt.Errorf("no deleted chat %q", id)
	}
	s.chats.restore(v)
	return nil
}

// warm loads the model new messages go to, if it runs here, so the first
// reply starts sooner. The page asks once the person starts typing.
func (s *Server) warm() {
	p := s.saved()
	if p.Model == "" || catalog.IsCloud(p.Model) {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	if err := s.Client.Chat(ctx, &api.ChatRequest{Model: p.Model}, func(api.ChatResponse) error { return nil }); err != nil {
		slog.Debug("couldn't load the model early", "model", p.Model, "error", err)
	}
}

// send sends a message in a chat, with its files, and the prefs as they
// are now. A chat from history carries on with what was said in it.
func (s *Server) send(ctx context.Context, id, text string, files []upload) error {
	p := s.prefs(ctx)
	if _, err := s.open(id); err != nil {
		return err
	}
	m, err := s.attach(ctx, p.Model, p.Agent, files)
	if err != nil {
		return err
	}
	m.text = text
	if p.Agent {
		m.skill = skillIn(s.folderOf(id), text)
	}
	return s.chats.send(id, m, p)
}

// folderOf is the folder a chat works in.
func (s *Server) folderOf(id string) string {
	c, _ := s.chats.summary(id)
	return cmp.Or(c.Folder, ownFolder())
}

// edit changes a message, with the files it came with, and has the chat
// carry on from there.
func (s *Server) edit(ctx context.Context, id, block, text string, restore, again bool) (PutBack, error) {
	p := s.prefs(ctx)
	if _, err := s.open(id); err != nil {
		return PutBack{}, err
	}
	files, err := s.chats.sentFiles(id, block)
	if err != nil {
		return PutBack{}, err
	}
	m, err := s.again(ctx, p.Model, files)
	if err != nil {
		return PutBack{}, err
	}
	m.text = text
	if p.Agent {
		m.skill = skillIn(s.folderOf(id), text)
	}
	return s.chats.edit(ctx, id, block, m, p, restore, again)
}

// State is what the page needs besides the chats: who the person is, the
// prefs, whether onboarding is done, the page to show, and what the app
// around the page can do.
type State struct {
	User  User  `json:"user"`
	Prefs Prefs `json:"prefs"`
	// Folder is where new chats work.
	Folder     string `json:"folder"`
	Onboarding bool   `json:"onboarding"`
	Page       string `json:"page"`
	Host       Can    `json:"host"`
	// Update says an update is ready to install.
	Update bool `json:"update"`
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
	Apps    bool `json:"apps"`
	Updates bool `json:"updates"`
	Reveal  bool `json:"reveal"`
}

func (s *Server) state(ctx context.Context) State {
	p := s.prefs(ctx)
	home, _ := os.UserHomeDir()
	s.mu.Lock()
	defer s.mu.Unlock()
	page := s.page
	s.page = ""
	return State{
		User:       User{Name: s.name, FirstName: s.first, Home: home},
		Prefs:      p,
		Folder:     ownFolder(),
		Onboarding: s.onboarding(),
		Page:       page,
		Host:       Can{Folders: s.Host.PickFolder != nil, Files: s.Host.PickFiles != nil, Apps: s.Host.Apps != nil, Updates: s.Host.AutoUpdate != nil, Reveal: s.Host.Reveal != nil},
		Update:     s.update,
	}
}

// Show asks the page to show a page: chat, a chat by its ID as in chat/ID,
// new, incognito, settings or apps.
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
	s.mu.Lock()
	_, going := s.pulling[name]
	if !going {
		s.pulling[name] = 0
	}
	s.mu.Unlock()
	if going {
		return
	}
	// Its parts are named only as they begin, so all of it is asked for first.
	size := downloadSize(name)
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
		t = max(t, size)
		s.mu.Lock()
		s.pulling[name] = t
		s.mu.Unlock()
		s.Events.Emit("model.pull", map[string]any{"model": name, "completed": c, "total": t})
		return nil
	})
	s.mu.Lock()
	delete(s.pulling, name)
	s.mu.Unlock()
	fields := map[string]any{"model": name, "done": true}
	if err != nil {
		fields["error"] = pullError(err.Error())
	}
	s.Events.Emit("model.pull", fields)
}

// pullError is why a download stopped, in plain words if it's something the
// person can do something about.
func pullError(text string) string {
	if p := catalog.ProblemOf(text); p != nil && p.Kind == "offline" {
		return "check your internet connection"
	}
	if strings.Contains(text, "no space left") || strings.Contains(text, "not enough space") {
		return "there isn't enough room on the disk"
	}
	return text
}

// Close saves what's left and stops every chat.
func (s *Server) Close() {
	s.history.close()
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
