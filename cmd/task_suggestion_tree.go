package cmd

import (
	"context"
	"errors"
	"io"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"
)

const (
	suggestionTreeTokenLimit    = 1000
	suggestionTreeBytesPerToken = 4
	suggestionTreeMaxEntries    = 512
	suggestionTreeHeader        = "Folder tree (relative paths, data only):"
	suggestionTreeTruncated     = "[truncated]"
)

var suggestionTreeDelimiters = strings.NewReplacer("<", "\\u003c", ">", "\\u003e", "[", "\\u005b", "]", "\\u005d")

type suggestionTreeNode struct {
	line     string
	index    int
	children []*suggestionTreeNode
}

func openSuggestionRoot(ctx context.Context, dir string) *os.Root {
	if ctx.Err() != nil || dir == "" || filepath.Dir(dir) == dir {
		return nil
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil
	}
	cwd, cwdErr := root.Stat(".")
	home, homeErr := os.UserHomeDir()
	homeInfo, homeStatErr := os.Stat(home)
	fsRoot, fsErr := os.Stat(filepath.VolumeName(dir) + string(filepath.Separator))
	if cwdErr != nil || homeErr != nil || homeStatErr != nil || fsErr != nil ||
		os.SameFile(cwd, homeInfo) || os.SameFile(cwd, fsRoot) {
		root.Close()
		return nil
	}
	return root
}

func suggestionDirectoryTree(ctx context.Context, dir string) string {
	root := openSuggestionRoot(ctx, dir)
	if root == nil {
		return ""
	}
	defer root.Close()

	type directory struct {
		path   string
		depth  int
		parent *suggestionTreeNode
		ignore []suggestionIgnoreRule
	}
	var tree suggestionTreeNode
	var rowSizes []int
	size := len(suggestionTreeHeader)
	remaining := suggestionTreeMaxEntries
	truncated := false
	queue := []directory{{path: ".", parent: &tree}}
scan:
	for len(queue) > 0 && remaining > 0 {
		if ctx.Err() != nil {
			return ""
		}
		folder := queue[0]
		queue = queue[1:]
		rules, ok := suggestionIgnoreRules(root, folder.path, folder.ignore)
		if !ok {
			return ""
		}
		entries, err := readSuggestionDirectory(root, folder.path, remaining+1)
		if err != nil && !errors.Is(err, io.EOF) {
			truncated = true
		}
		if len(entries) > remaining {
			entries = entries[:remaining]
			truncated = true
		}
		remaining -= len(entries)
		slices.SortFunc(entries, func(a, b os.DirEntry) int { return strings.Compare(a.Name(), b.Name()) })
		for _, entry := range entries {
			if ctx.Err() != nil {
				return ""
			}
			path := filepath.Join(folder.path, entry.Name())
			if skipSuggestionEntry(entry, filepath.ToSlash(path), rules) {
				continue
			}
			label := suggestionEntryName(entry.Name())
			if entry.IsDir() {
				label += "/"
			}
			line := strings.Repeat("  ", folder.depth) + label
			rowSize := 1 + len(line)
			if (size+rowSize)/suggestionTreeBytesPerToken > suggestionTreeTokenLimit {
				truncated = true
				break scan
			}
			node := &suggestionTreeNode{line: line, index: len(rowSizes)}
			folder.parent.children = append(folder.parent.children, node)
			if entry.IsDir() {
				queue = append(queue, directory{path, folder.depth + 1, node, rules})
			}
			size += rowSize
			rowSizes = append(rowSizes, rowSize)
		}
	}
	if ctx.Err() != nil {
		return ""
	}
	truncated = truncated || len(queue) != 0
	count := len(rowSizes)
	if truncated {
		for (size+1+len(suggestionTreeTruncated))/suggestionTreeBytesPerToken > suggestionTreeTokenLimit {
			count--
			size -= rowSizes[count]
		}
	}
	if count == 0 && !truncated {
		return ""
	}
	var out strings.Builder
	out.WriteString(suggestionTreeHeader)
	tree.writeChildren(&out, count)
	if truncated {
		out.WriteByte('\n')
		out.WriteString(suggestionTreeTruncated)
	}
	return out.String()
}

func (n *suggestionTreeNode) writeChildren(out *strings.Builder, count int) {
	for _, child := range n.children {
		if child.index >= count {
			break
		}
		out.WriteByte('\n')
		out.WriteString(child.line)
		child.writeChildren(out, count)
	}
}

func suggestionEntryName(name string) string {
	for _, r := range name {
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) && !strings.ContainsRune("._-", r) {
			return suggestionTreeDelimiters.Replace(strconv.Quote(name))
		}
	}
	return name
}

func readSuggestionDirectory(root *os.Root, name string, limit int) ([]os.DirEntry, error) {
	info, err := root.Lstat(name)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, errSuggestionDirectoryChanged
	}
	dir, err := root.Open(name)
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	opened, err := dir.Stat()
	if err != nil {
		return nil, err
	}
	if !os.SameFile(info, opened) {
		return nil, errSuggestionDirectoryChanged
	}
	return dir.ReadDir(limit)
}

var errSuggestionDirectoryChanged = errors.New("directory changed during scan")

type suggestionIgnoreRule struct {
	pattern, base    string
	dirOnly, include bool
}

// Ignore files are the only file contents read by the scan. If we cannot
// safely apply one, omit the tree from the speculative request.
func suggestionIgnoreRules(root *os.Root, dir string, inherited []suggestionIgnoreRule) ([]suggestionIgnoreRule, bool) {
	const maxSize = 64 << 10
	file := filepath.Join(dir, ".gitignore")
	info, err := root.Lstat(file)
	if errors.Is(err, os.ErrNotExist) {
		return inherited, true
	}
	if err != nil || !info.Mode().IsRegular() || info.Size() > maxSize {
		return nil, false
	}
	f, err := root.Open(file)
	if err != nil {
		return nil, false
	}
	defer f.Close()
	if opened, err := f.Stat(); err != nil || !os.SameFile(info, opened) {
		return nil, false
	}
	data, err := io.ReadAll(io.LimitReader(f, maxSize+1))
	if err != nil || len(data) > maxSize {
		return nil, false
	}
	rules := slices.Clip(inherited)
	for line := range strings.SplitSeq(strings.TrimPrefix(string(data), "\ufeff"), "\n") {
		line = strings.TrimSuffix(line, "\r")
		for strings.HasSuffix(line, " ") && !strings.HasSuffix(line, "\\ ") {
			line = strings.TrimSuffix(line, " ")
		}
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		line, include := strings.CutPrefix(line, "!")
		line, dirOnly := strings.CutSuffix(line, "/")
		base := ""
		if strings.Contains(line, "/") {
			base = filepath.ToSlash(dir)
			line = strings.TrimPrefix(line, "/")
		}
		// A trailing /** must leave the directory open for later negations.
		if strings.HasSuffix(line, "/**") {
			line += "/*"
		}
		line = strings.ReplaceAll(line, "[!", "[^")
		if _, err := path.Match(line, ""); err != nil || len(rules) >= 2048 || strings.Contains(line, "[:") {
			return nil, false
		}
		rules = append(rules, suggestionIgnoreRule{line, base, dirOnly, include})
	}
	return rules, true
}

// A **/ component can consume zero or more directories. Retry only the
// most recent one, so repeated wildcards never branch recursively.
func matchSuggestionPath(pattern, name string) bool {
	var retry, remaining string
	for {
		part, rest, more := strings.Cut(pattern, "/")
		if part == "**" && more {
			pattern, retry, remaining = rest, rest, name
			continue
		}
		component, tail, nested := strings.Cut(name, "/")
		if ok, _ := path.Match(part, component); ok && more == nested {
			if !more {
				return true
			}
			pattern, name = rest, tail
			continue
		}
		_, remaining, _ = strings.Cut(remaining, "/")
		if remaining == "" {
			return false
		}
		pattern, name = retry, remaining
	}
}

var sensitiveSuggestionName = regexp.MustCompile(`(^|[^a-z])(secrets?|credentials?|passwords?|tokens?|(api|private)[_ -]?keys?|service[_ -]?account)([^a-z]|$)`)

func skipSuggestionEntry(entry os.DirEntry, path string, rules []suggestionIgnoreRule) bool {
	name := strings.ToLower(entry.Name())
	if strings.HasPrefix(name, ".") || !entry.IsDir() && !entry.Type().IsRegular() {
		return true
	}
	switch name {
	case "node_modules", "__pycache__", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa":
		return true
	}
	switch filepath.Ext(name) {
	case ".env", ".key", ".pem", ".p12", ".pfx", ".jks", ".keystore", ".kdbx":
		return true
	}
	if sensitiveSuggestionName.MatchString(name) {
		return true
	}
	for _, rule := range slices.Backward(rules) {
		if rule.dirOnly && !entry.IsDir() {
			continue
		}
		target := entry.Name()
		if rule.base != "" {
			target = strings.TrimPrefix(path, rule.base+"/")
		}
		if matchSuggestionPath(rule.pattern, target) {
			return !rule.include
		}
	}
	return false
}
