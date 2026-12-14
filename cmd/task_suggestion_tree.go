package cmd

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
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
			if skipSuggestionEntry(entry) {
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
				queue = append(queue, directory{filepath.Join(folder.path, entry.Name()), folder.depth + 1, node})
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

func skipSuggestionEntry(entry os.DirEntry) bool {
	switch entry.Name() {
	case ".git", ".hg", ".svn", "node_modules", ".venv", "__pycache__":
		return true
	}
	return !entry.IsDir() && !entry.Type().IsRegular()
}
