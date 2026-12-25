package chat

import (
	"cmp"
	"context"
	"errors"
	"io/fs"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

const (
	maxMentions     = 50
	maxProjectFiles = 200_000
	projectFilesAge = 5 * time.Second
)

// projectFiles is what @ searches. It is listed again in the background for a
// new mention, and the last list stays in use until then.
type projectFiles struct {
	dir     string
	paths   []projectPath
	listed  time.Time
	loading bool

	query string
	found []chatCompletion // for query
}

type projectPath struct{ path, lower string }

type filesMsg struct {
	dir   string
	paths []projectPath
}

// listFiles starts a search of the project once there is a mention to complete.
func (m *composer) listFiles(ctx context.Context, dir string) tea.Cmd {
	if _, _, ok := activeMentionToken(m.input, m.normalizedInputCursor()); !ok || m.files.loading ||
		m.files.dir == dir && time.Since(m.files.listed) < projectFilesAge {
		return nil
	}
	m.files.loading = true
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
		defer cancel()
		return filesMsg{dir, listProject(ctx, dir)}
	}
}

func (m *composer) listedFiles(v filesMsg) {
	m.files = projectFiles{dir: v.dir, paths: v.paths, listed: time.Now()}
}

func listProject(ctx context.Context, dir string) []projectPath {
	if !searchable(dir) {
		return nil
	}
	var names []string
	// A project's own Git settings can name a command to run here.
	git := exec.CommandContext(ctx, "git", "-c", "core.fsmonitor=false", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--deduplicate")
	git.Dir = dir
	git.Env = append(os.Environ(), "GIT_OPTIONAL_LOCKS=0")
	if out, err := git.Output(); err == nil {
		names = strings.Split(strings.TrimSuffix(string(out), "\x00"), "\x00")
	} else {
		stop := errors.New("enough")
		_ = filepath.WalkDir(dir, func(file string, entry fs.DirEntry, err error) error {
			if ctx.Err() != nil || len(names) >= maxProjectFiles {
				return stop
			}
			switch {
			case file == dir:
			case err != nil || strings.HasPrefix(entry.Name(), ".") || entry.Name() == "node_modules":
				if entry != nil && entry.IsDir() {
					return filepath.SkipDir
				}
			case !entry.IsDir():
				if name, err := filepath.Rel(dir, file); err == nil {
					names = append(names, filepath.ToSlash(name))
				}
			}
			return nil
		})
	}
	names = names[:min(len(names), maxProjectFiles)]
	seen := make(map[string]bool)
	paths := make([]projectPath, 0, len(names))
	for _, name := range names {
		if name == "" {
			continue
		}
		for folder := path.Dir(name); folder != "." && !seen[folder]; folder = path.Dir(folder) {
			seen[folder] = true
			paths = append(paths, projectPath{folder + "/", strings.ToLower(folder) + "/"})
		}
		paths = append(paths, projectPath{name, strings.ToLower(name)})
	}
	return paths
}

// searchable keeps @ from reading through a whole home folder or disk.
func searchable(dir string) bool {
	home, _ := os.UserHomeDir()
	return dir != home && filepath.Dir(dir) != dir
}

func (m *composer) mentionCompletions(dir string) []chatCompletion {
	_, query, ok := activeMentionToken(m.input, m.normalizedInputCursor())
	if !ok {
		return nil
	}
	if m.files.found != nil && m.files.query == query {
		return m.files.found
	}
	found := m.findFiles(dir, filepath.ToSlash(query))
	if len(found) == 0 {
		if m.files.loading {
			return nil
		}
		found = []chatCompletion{{label: "No matching files"}}
	}
	m.files.query, m.files.found = query, found
	return found
}

// findFiles puts the folder being typed first, then names that start with the
// query, names that contain it, and paths that do.
func (m *composer) findFiles(dir, query string) []chatCompletion {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil
	}
	defer root.Close()

	folder, prefix := path.Split(query)
	hidden := strings.HasPrefix(prefix, ".") || strings.Contains("/"+folder, "/.")
	prefix, query = strings.ToLower(prefix), strings.ToLower(query)
	var found []chatCompletion
	add := func(name string) {
		if !slices.ContainsFunc(found, func(c chatCompletion) bool { return c.value == name }) {
			found = append(found, chatCompletion{value: name, label: name, directory: strings.HasSuffix(name, "/")})
		}
	}

	var entries []fs.DirEntry
	if open, err := root.Open(path.Clean("./" + folder)); err == nil {
		entries, _ = open.ReadDir(-1)
		open.Close()
	}
	slices.SortFunc(entries, func(a, b fs.DirEntry) int {
		if a.IsDir() != b.IsDir() {
			return map[bool]int{true: -1, false: 1}[a.IsDir()]
		}
		return strings.Compare(strings.ToLower(a.Name()), strings.ToLower(b.Name()))
	})
	for _, entry := range entries {
		name := entry.Name()
		if !strings.HasPrefix(strings.ToLower(name), prefix) || !hidden && strings.HasPrefix(name, ".") {
			continue
		}
		if entry.IsDir() {
			name += "/"
		}
		if add(folder + name); len(found) == maxMentions {
			return found
		}
	}
	if query == "" || prefix == "" {
		return found
	}

	type match struct {
		path string
		rank int
	}
	var matches []match
	for _, p := range m.files.paths {
		if !strings.Contains(p.lower, query) || !hidden && (p.path[0] == '.' || strings.Contains(p.path, "/.")) {
			continue
		}
		rank := 2
		if name := path.Base(p.lower); strings.HasPrefix(name, query) {
			rank = 0
		} else if strings.Contains(name, query) {
			rank = 1
		}
		matches = append(matches, match{p.path, rank})
	}
	slices.SortFunc(matches, func(a, b match) int {
		return cmp.Or(a.rank-b.rank, len(a.path)-len(b.path), strings.Compare(a.path, b.path))
	})
	for _, match := range matches {
		if len(found) == maxMentions {
			break
		}
		// Git also lists files that were just deleted.
		if _, err := root.Lstat(strings.TrimSuffix(match.path, "/")); err == nil {
			add(match.path)
		}
	}
	return found
}
