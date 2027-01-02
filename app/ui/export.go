//go:build windows || darwin || linux

package ui

import (
	"cmp"
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// export saves a chat as a Markdown file, where the person says, and returns
// what they called it, or "" if they changed their mind.
func (s *Server) export(id string) (string, error) {
	if s.Host.SaveFile == nil {
		return "", errors.New("this app can't save files")
	}
	snap, err := s.open(id)
	if err != nil {
		return "", err
	}
	name := cmp.Or(strings.Trim(unsafeInName.ReplaceAllString(snap.Chat.Title, "-"), " .-"), "Chat")
	path, err := s.Host.SaveFile(name + ".md")
	if err != nil || path == "" {
		return "", err
	}
	if err := os.WriteFile(path, []byte(markdown(snap.Transcript)), 0o644); err != nil {
		return "", err
	}
	return filepath.Base(path), nil
}

// unsafeInName is what a file's name can't have in it, on a Mac or Windows.
var unsafeInName = regexp.MustCompile(`[/\\:*?"<>|\x00-\x1f]+`)

// markdown is a chat as Markdown: its name and when it began, then what each
// said, under their name. What a reply did is a line each, in italics.
func markdown(t Transcript) string {
	var b strings.Builder
	add := func(s string) { b.WriteString(strings.TrimSpace(s) + "\n\n") }
	add("# " + cmp.Or(t.Chat.Title, "Chat"))
	if len(t.Blocks) > 0 && t.Blocks[0].Time > 0 {
		add(time.UnixMilli(t.Blocks[0].Time).Format("January 2, 2006"))
	}
	// A reply's model is at its end.
	models := make([]string, len(t.Blocks))
	model := t.Chat.Model
	for i := len(t.Blocks) - 1; i >= 0; i-- {
		if t.Blocks[i].Kind == "end" {
			model = cmp.Or(t.Blocks[i].Model, model)
		}
		models[i] = model
	}
	who := ""
	says := func(name string) {
		if name != who {
			add("**" + name + "**")
			who = name
		}
	}
	for i, block := range t.Blocks {
		switch block.Kind {
		case "user":
			who = ""
			says("You")
			for _, f := range block.Files {
				add("*" + f.Name + "*")
			}
			if block.Text != "" {
				add(block.Text)
			}
		case "text":
			if strings.TrimSpace(block.Text) != "" {
				says(modelName(models[i]))
				add(block.Text)
			}
		case "tool":
			if block.State == "done" || block.State == "failed" || block.State == "stopped" {
				says(modelName(models[i]))
				if c := firstLine(command(block.Args)); c != "" {
					add("*Run* `" + c + "`")
				} else {
					add("*" + firstLine(asking(block.Name, block.Args)) + "*")
				}
			}
		case "error":
			says(modelName(models[i]))
			add("*" + block.Text + "*")
		}
	}
	return strings.TrimSpace(b.String()) + "\n"
}
