//go:build windows || darwin

package ui

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/agent"
)

// What the message box offers as the person types / and @, as Ollama's agent in
// the terminal does: skills, and files in the folder the chat works in.

// skill is a skill as the page lists it.
type skill struct {
	Name        string `json:"name"`
	Description string `json:"description"`
}

// skills are the person's, and those of the folder a chat works in.
func skills(folder string) []skill {
	list := []skill{}
	if found, _ := agent.LoadDefaultSkills(folder); found != nil {
		for _, s := range found.List() {
			list = append(list, skill{s.Name, strings.Join(strings.Fields(s.Description), " ")})
		}
	}
	return list
}

// skillIn is the skill a message names, as "/review the last commit" does, or
// "" if it doesn't.
func skillIn(folder, text string) string {
	if !strings.Contains(text, "/") {
		return ""
	}
	found, _ := agent.LoadDefaultSkills(folder)
	if found == nil {
		return ""
	}
	for _, word := range strings.Fields(text) {
		if name, ok := strings.CutPrefix(word, "/"); ok && name != "" {
			if s, err := found.Load(name); err == nil {
				return s.Name
			}
		}
	}
	return ""
}

// importSkills copies the skills of another app, claude or codex, and says how
// it went.
func importSkills(source string) (string, error) {
	if source != "claude" && source != "codex" {
		return "", errors.New("skills come from claude or codex")
	}
	got, err := agent.ImportSkills(source)
	if err != nil {
		return "", err
	}
	said := fmt.Sprintf("Imported %d skills", len(got.Imported))
	switch {
	case len(got.Imported) == 1:
		said = "Imported 1 skill"
	case len(got.Imported) == 0 && len(got.Existing) > 0:
		said = "Those skills are here already"
	case len(got.Imported) == 0:
		said = "There are no skills to import"
	}
	if n := len(got.Failures); n > 0 {
		said += fmt.Sprintf(". %d couldn't be read", n)
	}
	return said, nil
}

const (
	// maxOffered is how many files are offered at a time.
	maxOffered = 8
	// maxLooked is how many files in a folder that isn't in a repository are
	// looked at, for at most maxLooking.
	maxLooked  = 20000
	maxLooking = 300 * time.Millisecond
)

// findFiles finds files and folders in a folder by part of their names, those
// whose names begin with it first, then those that aren't hidden, and those
// nearest the top. Folders end in a slash.
func findFiles(ctx context.Context, folder, text string) []string {
	text = strings.ToLower(filepath.ToSlash(text))
	type match struct {
		path                string
		rank, hidden, depth int
	}
	var found []match
	seen := make(map[string]bool)
	add := func(p string) {
		if seen[p] {
			return
		}
		seen[p] = true
		whole := strings.ToLower(p)
		name := path.Base(whole)
		m := match{path: p, depth: strings.Count(strings.TrimSuffix(p, "/"), "/")}
		if strings.HasPrefix(p, ".") || strings.Contains(p, "/.") {
			m.hidden = 1
		}
		switch {
		case strings.HasPrefix(name, text), strings.HasPrefix(whole, text):
		case strings.Contains(name, text):
			m.rank = 1
		case strings.Contains(whole, text):
			m.rank = 2
		default:
			return
		}
		found = append(found, m)
	}
	for _, p := range filesIn(ctx, folder) {
		if p == "" {
			continue
		}
		add(p)
		for dir := path.Dir(strings.TrimSuffix(p, "/")); dir != "."; dir = path.Dir(dir) {
			add(dir + "/")
		}
	}
	slices.SortFunc(found, func(a, b match) int {
		return cmp.Or(a.rank-b.rank, a.hidden-b.hidden, a.depth-b.depth, strings.Compare(strings.ToLower(a.path), strings.ToLower(b.path)))
	})
	list := []string{}
	for _, m := range found[:min(len(found), maxOffered)] {
		list = append(list, m.path)
	}
	return list
}

// filesIn lists the files in a folder by their paths in it: in a repository,
// those Git doesn't ignore, and elsewhere, those that aren't hidden. Of the home
// folder it's only what's at the top, as a Mac asks before an app looks in what's
// in it.
func filesIn(ctx context.Context, folder string) []string {
	home, _ := os.UserHomeDir()
	if folder != home && inRepo(folder) {
		if out, err := git(ctx, folder, "ls-files", "--cached", "--others", "--exclude-standard", "-z"); err == nil {
			return strings.Split(strings.TrimSuffix(out, "\x00"), "\x00")
		}
	}
	var files []string
	until := time.Now().Add(maxLooking)
	filepath.WalkDir(folder, func(p string, d fs.DirEntry, err error) error {
		switch {
		case err != nil:
			return nil //nolint:nilerr // what can't be read isn't offered
		case p == folder:
			return nil
		case len(files) >= maxLooked || time.Now().After(until) || ctx.Err() != nil:
			return fs.SkipAll
		case strings.HasPrefix(d.Name(), ".") || d.Name() == "node_modules":
			if d.IsDir() {
				return fs.SkipDir
			}
			return nil
		}
		rel, _ := filepath.Rel(folder, p)
		rel = filepath.ToSlash(rel)
		if d.IsDir() {
			files = append(files, rel+"/")
			if folder == home {
				return fs.SkipDir
			}
			return nil
		}
		files = append(files, rel)
		return nil
	})
	return files
}
