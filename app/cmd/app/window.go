//go:build windows || darwin || linux

package main

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"strings"
	"time"

	"github.com/ollama/ollama/app/dialog"
	"github.com/ollama/ollama/app/ui"
)

// The window shows the page: the React app in app/ui/app, built into the
// binary. The page talks to Go one way: it sends an operation, a name and
// JSON arguments, and gets back a result or an error. Go talks to the page
// one way: it sends events. On macOS the window is a WKWebView, and the
// page's messages come through a WKScriptMessageHandlerWithReply
// (window_darwin.m); on Windows it's WebView2 (window_windows.go); on Linux
// it's WebKitGTK (window_linux.c).

// page runs the page's operations. It's set before the window opens.
var page *ui.Server

// call runs one operation from the page and returns its result as JSON.
func call(ctx context.Context, op string, args json.RawMessage) (json.RawMessage, error) {
	if page == nil {
		return nil, errors.New("Ollama is starting")
	}
	start := time.Now()
	result, err := page.Handle(ctx, op, args)
	if err != nil {
		slog.Debug("page operation failed", "op", op, "took", time.Since(start), "error", err)
		return nil, err
	}
	slog.Debug("page operation", "op", op, "took", time.Since(start))
	return json.Marshal(result)
}

// pageMessage is what the page sends: an operation and its arguments. On
// Windows, ID matches the reply to the call.
type pageMessage struct {
	ID   json.RawMessage `json:"id,omitempty"`
	Op   string          `json:"op"`
	Args json.RawMessage `json:"args,omitempty"`
}

// show has the page show one of the app's paths, as the menus and ollama://
// links name them. "/" leaves it as it is.
func show(path string) {
	if page == nil {
		return
	}
	switch path {
	case "/settings":
		page.Show("settings")
	case "/connect":
		page.Show("apps")
	case "/c/new":
		page.Show("new")
	case "/c/incognito":
		page.Show("incognito")
	default:
		if id, ok := strings.CutPrefix(path, "/c/"); ok {
			page.Show("chat/" + id)
		}
	}
}

// pickFiles asks the person to choose files.
func pickFiles(title string) ([]string, error) {
	paths, err := dialog.Files().Title(title).Browse()
	if errors.Is(err, dialog.ErrCancelled) {
		return nil, nil
	}
	return paths, err
}

// saveFile asks the person where to save a file called name.
func saveFile(name string) (string, error) {
	path, err := dialog.Save(name).Browse()
	if errors.Is(err, dialog.ErrCancelled) {
		return "", nil
	}
	return path, err
}

// pickFolder asks the person to choose a folder.
func pickFolder(title string) (string, error) {
	dir, err := dialog.Directory().Title(title).ShowHidden(true).Browse()
	if errors.Is(err, dialog.ErrCancelled) {
		return "", nil
	}
	return dir, err
}
