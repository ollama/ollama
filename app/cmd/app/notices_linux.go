//go:build linux

package main

import (
	"log/slog"
	"sync"

	"github.com/godbus/dbus/v5"

	"github.com/ollama/ollama/app/ui"
)

const (
	notifications     = "org.freedesktop.Notifications"
	notificationsPath = dbus.ObjectPath("/org/freedesktop/Notifications")
)

var notices struct {
	sync.Mutex
	watching bool
	// ids are the notifications showing, by chat: one chat has one, its
	// latest.
	ids map[string]uint32
}

// notify shows a notification about a chat, unless the person is looking at
// the window. Clicking it opens the chat.
func notify(n ui.Notice) {
	if active.Load() {
		return
	}
	conn, err := dbus.SessionBus()
	if err != nil {
		slog.Debug("no session bus for notifications", "error", err)
		return
	}
	notices.Lock()
	defer notices.Unlock()
	if !notices.watching {
		notices.watching = true
		notices.ids = map[string]uint32{}
		watchNotices(conn)
	}
	var id uint32
	err = conn.Object(notifications, notificationsPath).Call(notifications+".Notify", 0,
		"Ollama", notices.ids[n.Chat], "ollama", n.Title, n.Body,
		[]string{"default", "Open"}, map[string]dbus.Variant{"desktop-entry": dbus.MakeVariant("ollama-app")}, int32(-1),
	).Store(&id)
	if err != nil {
		slog.Debug("could not show a notification", "error", err)
		return
	}
	notices.ids[n.Chat] = id
}

// watchNotices has clicks on notifications open their chats.
func watchNotices(conn *dbus.Conn) {
	if err := conn.AddMatchSignal(dbus.WithMatchInterface(notifications), dbus.WithMatchMember("ActionInvoked")); err != nil {
		slog.Debug("could not watch notifications", "error", err)
		return
	}
	signals := make(chan *dbus.Signal, 16)
	conn.Signal(signals)
	go func() {
		for s := range signals {
			if s.Name != notifications+".ActionInvoked" || len(s.Body) == 0 {
				continue
			}
			id, ok := s.Body[0].(uint32)
			if !ok {
				continue
			}
			var chat string
			notices.Lock()
			for c, i := range notices.ids {
				if i == id {
					chat = c
				}
			}
			notices.Unlock()
			if chat != "" {
				openUI("/c/" + chat)
			}
		}
	}()
}

var awake struct {
	sync.Mutex
	// release ends the inhibition in place.
	release func()
}

// keepAwake keeps the computer from going to sleep by itself while a chat
// works.
func keepAwake(on bool) {
	awake.Lock()
	defer awake.Unlock()
	if !on {
		if awake.release != nil {
			awake.release()
			awake.release = nil
		}
		return
	}
	if awake.release == nil {
		awake.release = inhibitSleep()
	}
}

// inhibitSleep asks the desktop not to sleep: KDE, XFCE and others offer the
// first interface, GNOME the second.
func inhibitSleep() func() {
	conn, err := dbus.SessionBus()
	if err != nil {
		return nil
	}
	const reason = "Ollama is working"
	var cookie uint32
	power := conn.Object("org.freedesktop.PowerManagement.Inhibit", "/org/freedesktop/PowerManagement/Inhibit")
	if power.Call("org.freedesktop.PowerManagement.Inhibit.Inhibit", 0, "Ollama", reason).Store(&cookie) == nil {
		return func() { power.Call("org.freedesktop.PowerManagement.Inhibit.UnInhibit", 0, cookie) }
	}
	// 4 is suspending, 8 is the session going idle.
	gnome := conn.Object("org.gnome.SessionManager", "/org/gnome/SessionManager")
	if err := gnome.Call("org.gnome.SessionManager.Inhibit", 0, "ollama-app", uint32(0), reason, uint32(4|8)).Store(&cookie); err != nil {
		slog.Debug("could not keep the computer awake", "error", err)
		return nil
	}
	return func() { gnome.Call("org.gnome.SessionManager.Uninhibit", 0, cookie) }
}
