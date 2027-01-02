//go:build linux

package tray

import (
	"context"
	"errors"
	"fmt"
	"log"
	"strings"
	"sync"
	"time"

	"github.com/godbus/dbus/v5"

	"github.com/ollama/ollama/internal/service"
)

const (
	serviceName = "org.ollama.Tray"
	itemPath    = dbus.ObjectPath("/StatusNotifierItem")
	menuPath    = dbus.ObjectPath("/MenuBar")

	// At login the app can start before the desktop's tray is there.
	hostWait  = 30 * time.Second
	hostRetry = 500 * time.Millisecond
)

type toolTip struct {
	IconName   string
	IconPixmap []pixmap
	Title      string
	Subtitle   string
}

type layoutItem struct {
	ID       int32
	Props    map[string]dbus.Variant
	Children []dbus.Variant
}

type propertyItem struct {
	ID    int32
	Props map[string]dbus.Variant
}

type tray struct {
	conn        *dbus.Conn
	mgr         *service.Manager
	iconPixmaps []pixmap
	handlers    menuHandlers
	quitCh      chan struct{}
	quitOnce    sync.Once
	mu          sync.Mutex
	revision    uint32
	items       map[int32]*menuItem
	menuSig     string
	lastStatus  service.Status
	busy        string
	subtitle    string
	nextDynamic int32
}

// AppCallbacks links the tray to the desktop app window. Both callbacks are
// optional; when Open is nil the tray runs standalone without app menu items.
type AppCallbacks struct {
	Open           func(path string)
	Quit           func()
	InstallService func(context.Context) error
}

// Options configures a tray instance.
type Options struct {
	// Interval is how often the server status is refreshed. Zero means 5s.
	Interval time.Duration
	// App links the tray to an app window.
	App *AppCallbacks
	// OnReady is called after the tray is registered with the host.
	OnReady func()
}

// Run registers the tray icon and blocks until ctx is canceled or the menu's
// Quit item is selected.
func Run(ctx context.Context, mgr *service.Manager, opts Options) error {
	interval := opts.Interval
	if interval <= 0 {
		interval = 5 * time.Second
	}
	conn, err := dbus.SessionBus()
	if err != nil {
		return fmt.Errorf("connect to the session bus: %w", err)
	}
	reply, err := conn.RequestName(serviceName, dbus.NameFlagDoNotQueue)
	if err != nil {
		return fmt.Errorf("request tray bus name: %w", err)
	}
	if reply != dbus.RequestNameReplyPrimaryOwner {
		return errors.New("another Ollama tray instance is already running")
	}

	iconPixmaps := loadIconPixmaps()
	if iconPixmaps == nil {
		iconPixmaps = []pixmap{}
	}
	t := &tray{
		conn:        conn,
		mgr:         mgr,
		iconPixmaps: iconPixmaps,
		quitCh:      make(chan struct{}),
		revision:    1,
		nextDynamic: 1000,
	}
	t.handlers = menuHandlers{
		Start: func() {
			t.action("Starting", "Ollama service started", mgr.Start)
		},
		Stop: func() {
			t.action("Stopping", "Ollama service stopped", mgr.Stop)
		},
		Restart: func() {
			t.action("Restarting", "Ollama service restarted", mgr.Restart)
		},
		Refresh: t.refresh,
		Unload: func(name string) {
			t.action("Unloading "+name, "Unloaded "+name, func(ctx context.Context) error {
				return mgr.Unload(ctx, name)
			})
		},
	}
	if opts.App != nil {
		t.handlers.Open = opts.App.Open
		t.handlers.Quit = func() {
			if opts.App.Quit != nil {
				opts.App.Quit()
				return
			}
			t.quit()
		}
		if opts.App.InstallService != nil {
			t.handlers.InstallService = func() {
				t.action("Installing service", "Ollama user service installed", opts.App.InstallService)
			}
		}
	} else {
		t.handlers.Quit = t.quit
	}

	if err := t.export(); err != nil {
		return err
	}
	// Publish a valid menu before registering so a host that queries the item
	// immediately after registration never sees an empty layout.
	t.render(service.Status{Mode: service.ModeNone, Endpoint: mgr.Endpoint()})
	if err := retry(ctx, hostWait, hostRetry, t.register); err != nil {
		if ctx.Err() != nil {
			return nil //nolint:nilerr // quitting while waiting is no failure
		}
		return fmt.Errorf("no StatusNotifierItem host on the session bus (KDE, XFCE and Cinnamon have one, GNOME needs the AppIndicator extension): %w", err)
	}
	if opts.OnReady != nil {
		opts.OnReady()
	}
	t.update(mgr.Status(ctx))
	go t.poll(ctx, interval)

	select {
	case <-ctx.Done():
	case <-t.quitCh:
	}
	log.Printf("tray: exiting")
	return nil
}

func (t *tray) export() error {
	sni := map[string]any{
		"Activate": func(int32, int32) *dbus.Error {
			t.refresh()
			return nil
		},
		"SecondaryActivate": func(int32, int32) *dbus.Error {
			t.refresh()
			return nil
		},
		"ContextMenu": func(int32, int32) *dbus.Error { return nil },
		"Scroll":      func(int32, string) *dbus.Error { return nil },
	}
	menu := map[string]any{
		"GetLayout":          t.getLayout,
		"GetGroupProperties": t.getGroupProperties,
		"GetProperty":        t.getProperty,
		"Event":              t.event,
		"EventGroup":         t.eventGroup,
		"AboutToShow":        t.aboutToShow,
		"AboutToShowGroup":   t.aboutToShowGroup,
	}
	if err := t.conn.ExportMethodTable(sni, itemPath, "org.kde.StatusNotifierItem"); err != nil {
		return fmt.Errorf("export status notifier item: %w", err)
	}
	if err := t.conn.ExportMethodTable(menu, menuPath, "com.canonical.dbusmenu"); err != nil {
		return fmt.Errorf("export menu: %w", err)
	}
	if err := t.exportProperties(itemPath, t.sniProps); err != nil {
		return err
	}
	if err := t.exportProperties(menuPath, t.menuProps); err != nil {
		return err
	}
	return nil
}

func (t *tray) exportProperties(path dbus.ObjectPath, get func() map[string]dbus.Variant) error {
	table := map[string]any{
		"Get": func(_ string, name string) (dbus.Variant, *dbus.Error) {
			v, ok := get()[name]
			if !ok {
				return dbus.Variant{}, dbus.NewError("org.freedesktop.DBus.Error.InvalidArgs", []any{"unknown property " + name})
			}
			return v, nil
		},
		"GetAll": func(_ string) (map[string]dbus.Variant, *dbus.Error) {
			return get(), nil
		},
		"Set": func(_, _ string, _ dbus.Variant) *dbus.Error {
			return dbus.NewError("org.freedesktop.DBus.Error.PropertyReadOnly", []any{"read-only property"})
		},
	}
	if err := t.conn.ExportMethodTable(table, path, "org.freedesktop.DBus.Properties"); err != nil {
		return fmt.Errorf("export properties: %w", err)
	}
	return nil
}

func (t *tray) register() error {
	watcher := t.conn.Object("org.kde.StatusNotifierWatcher", "/StatusNotifierWatcher")
	if err := watcher.Call("org.kde.StatusNotifierWatcher.RegisterStatusNotifierItem", 0, serviceName).Err; err != nil {
		return fmt.Errorf("register tray icon: %w", err)
	}
	return nil
}

// retry calls f until it succeeds, and returns its last error once wait has
// passed or ctx is done.
func retry(ctx context.Context, wait, every time.Duration, f func() error) error {
	deadline := time.After(wait)
	for {
		err := f()
		if err == nil {
			return nil
		}
		select {
		case <-ctx.Done():
			return err
		case <-deadline:
			return err
		case <-time.After(every):
		}
	}
}

func (t *tray) iconName() string {
	if len(t.iconPixmaps) > 0 {
		return "ollama"
	}
	return "applications-system"
}

func (t *tray) sniProps() map[string]dbus.Variant {
	return map[string]dbus.Variant{
		"Category":            dbus.MakeVariant("ApplicationStatus"),
		"Id":                  dbus.MakeVariant("ollama"),
		"Title":               dbus.MakeVariant("Ollama"),
		"Status":              dbus.MakeVariant("Active"),
		"WindowId":            dbus.MakeVariant(int32(0)),
		"IconName":            dbus.MakeVariant(t.iconName()),
		"IconPixmap":          dbus.MakeVariant(t.iconPixmaps),
		"OverlayIconName":     dbus.MakeVariant(""),
		"OverlayIconPixmap":   dbus.MakeVariant([]pixmap{}),
		"AttentionIconName":   dbus.MakeVariant(""),
		"AttentionIconPixmap": dbus.MakeVariant([]pixmap{}),
		"AttentionMovieName":  dbus.MakeVariant(""),
		"ItemIsMenu":          dbus.MakeVariant(true),
		"Menu":                dbus.MakeVariant(menuPath),
		"ToolTip":             dbus.MakeVariant(t.toolTip()),
	}
}

func (t *tray) menuProps() map[string]dbus.Variant {
	return map[string]dbus.Variant{
		"Version":       dbus.MakeVariant(uint32(3)),
		"TextDirection": dbus.MakeVariant("ltr"),
		"Status":        dbus.MakeVariant("normal"),
		"IconThemePath": dbus.MakeVariant([]string{}),
	}
}

func (t *tray) toolTip() toolTip {
	t.mu.Lock()
	subtitle := t.subtitle
	t.mu.Unlock()
	return toolTip{
		IconName:   t.iconName(),
		IconPixmap: t.iconPixmaps,
		Title:      "Ollama",
		Subtitle:   subtitle,
	}
}

func (t *tray) getLayout(parentID int32, depth int32, _ []string) (uint32, layoutItem, *dbus.Error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if _, ok := t.items[parentID]; !ok {
		return t.revision, layoutItem{}, dbus.NewError("com.canonical.dbusmenu.Error", []any{"unknown id"})
	}
	return t.revision, t.layoutLocked(parentID, depth), nil
}

func (t *tray) layoutLocked(id int32, depth int32) layoutItem {
	m := t.items[id]
	item := layoutItem{ID: m.id, Props: m.project(), Children: []dbus.Variant{}}
	if depth == 0 {
		return item
	}
	for _, child := range m.children {
		item.Children = append(item.Children, dbus.MakeVariant(t.layoutLocked(child.id, depth-1)))
	}
	return item
}

func (t *tray) getGroupProperties(ids []int32, names []string) ([]propertyItem, *dbus.Error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(ids) == 0 {
		// An empty list means every item, per the DBusMenu specification.
		ids = make([]int32, 0, len(t.items))
		for id := range t.items {
			ids = append(ids, id)
		}
	}
	out := make([]propertyItem, 0, len(ids))
	for _, id := range ids {
		m, ok := t.items[id]
		if !ok {
			continue
		}
		props := m.project()
		if len(names) > 0 {
			filtered := make(map[string]dbus.Variant, len(names))
			for _, name := range names {
				if v, ok := props[name]; ok {
					filtered[name] = v
				}
			}
			props = filtered
		}
		out = append(out, propertyItem{ID: id, Props: props})
	}
	return out, nil
}

func (t *tray) getProperty(id int32, name string) (dbus.Variant, *dbus.Error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	m, ok := t.items[id]
	if !ok {
		return dbus.Variant{}, dbus.NewError("com.canonical.dbusmenu.Error", []any{"unknown id"})
	}
	v, ok := m.project()[name]
	if !ok {
		return dbus.Variant{}, dbus.NewError("com.canonical.dbusmenu.Error", []any{"unknown property"})
	}
	return v, nil
}

func (t *tray) event(id int32, eventID string, _ dbus.Variant, _ uint32) *dbus.Error {
	if eventID != "clicked" {
		return nil
	}
	t.mu.Lock()
	m := t.items[id]
	t.mu.Unlock()
	if m == nil || !m.enabled || m.onClick == nil {
		return nil
	}
	go m.onClick()
	return nil
}

type menuEvent struct {
	ID        int32
	EventID   string
	Data      dbus.Variant
	Timestamp uint32
}

// eventGroup implements the com.canonical.dbusmenu EventGroup method used by
// hosts that deliver several activations at once.
func (t *tray) eventGroup(events []menuEvent) ([]int32, *dbus.Error) {
	failed := []int32{}
	for _, e := range events {
		if err := t.event(e.ID, e.EventID, e.Data, e.Timestamp); err != nil {
			failed = append(failed, e.ID)
		}
	}
	return failed, nil
}

func (t *tray) aboutToShow(int32) (bool, *dbus.Error) {
	// Ask the host to re-read the layout when the menu opens. Some hosts keep
	// a cached menu while models load or unload.
	return true, nil
}

func (t *tray) aboutToShowGroup(ids []int32) ([]int32, []int32, *dbus.Error) {
	return append([]int32(nil), ids...), []int32{}, nil
}

func (t *tray) setMenu(root *menuItem) {
	t.mu.Lock()
	t.revision++
	revision := t.revision
	t.indexMenu(root)
	t.mu.Unlock()

	if err := t.conn.Emit(menuPath, "com.canonical.dbusmenu.LayoutUpdated", revision, int32(0)); err != nil {
		log.Printf("tray: emit LayoutUpdated: %v", err)
	}
}

// indexMenu maps ids to items. Model entries get a fresh id on every layout so
// a click on a menu the host still displays cannot resolve to a different model
// after the list changed.
func (t *tray) indexMenu(root *menuItem) {
	t.items = make(map[int32]*menuItem)
	var walk func(*menuItem)
	walk = func(m *menuItem) {
		if m.id >= idModelBase && m.id < idStart {
			t.nextDynamic++
			m.id = t.nextDynamic
		}
		t.items[m.id] = m
		for _, child := range m.children {
			walk(child)
		}
	}
	walk(root)
}

func (t *tray) render(st service.Status) {
	t.mu.Lock()
	t.lastStatus = st
	busy := t.busy
	t.mu.Unlock()

	root := buildMenu(st, busy, t.handlers)
	signature := menuSignature(root)

	t.mu.Lock()
	changed := signature != t.menuSig
	if changed {
		t.menuSig = signature
	}
	subtitle := st.Summary()
	if st.Running && len(st.Models) > 0 {
		subtitle = fmt.Sprintf("%s - %d models loaded", subtitle, len(st.Models))
	}
	if busy != "" {
		subtitle = busy + "..."
	}
	if st.Error != "" {
		subtitle += " - " + truncate(st.Error, 80)
	}
	tooltipChanged := subtitle != t.subtitle
	t.subtitle = subtitle
	t.mu.Unlock()

	if changed {
		t.setMenu(root)
	}
	if tooltipChanged {
		if err := t.conn.Emit(itemPath, "org.kde.StatusNotifierItem.NewToolTip"); err != nil {
			log.Printf("tray: emit NewToolTip: %v", err)
		}
	}
}

func (t *tray) update(st service.Status) {
	t.render(st)
}

func (t *tray) refresh() {
	go func() {
		t.render(t.mgr.Status(context.Background()))
	}()
}

func (t *tray) poll(ctx context.Context, interval time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			t.render(t.mgr.Status(ctx))
		}
	}
}

func (t *tray) action(name, done string, fn func(context.Context) error) {
	t.mu.Lock()
	if t.busy != "" {
		t.mu.Unlock()
		return
	}
	t.busy = name
	st := t.lastStatus
	t.mu.Unlock()
	t.render(st)

	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
		defer cancel()
		err := fn(ctx)

		t.mu.Lock()
		t.busy = ""
		t.mu.Unlock()
		t.render(t.mgr.Status(context.Background()))

		if err != nil {
			log.Printf("tray: %s failed: %v", name, err)
			t.notify("Ollama", truncate(name+" failed: "+err.Error(), 300))
			return
		}
		if done != "" {
			t.notify("Ollama", done)
		}
	}()
}

func (t *tray) quit() {
	t.quitOnce.Do(func() {
		close(t.quitCh)
	})
}

func (t *tray) notify(title, body string) {
	body = strings.TrimSpace(body)
	if body == "" {
		return
	}
	obj := t.conn.Object("org.freedesktop.Notifications", "/org/freedesktop/Notifications")
	hints := map[string]dbus.Variant{
		"urgency": dbus.MakeVariant(byte(1)),
	}
	if err := obj.Call("org.freedesktop.Notifications.Notify", 0,
		"Ollama", uint32(0), t.iconName(), title, body, []string{}, hints, int32(5000)).Err; err != nil {
		log.Printf("tray: notify: %v", err)
	}
}
