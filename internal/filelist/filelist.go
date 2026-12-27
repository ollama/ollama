// Package filelist filters project directory listings for the agent and CLI.
package filelist

import (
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

var delimiters = strings.NewReplacer("<", "\\u003c", ">", "\\u003e", "[", "\\u005b", "]", "\\u005d")

func Name(name string) string {
	for _, r := range name {
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) && !strings.ContainsRune("._-", r) {
			return delimiters.Replace(strconv.Quote(name))
		}
	}
	return name
}

func ReadDir(root *os.Root, name string, limit int) ([]os.DirEntry, error) {
	info, err := root.Lstat(name)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, errDirectoryChanged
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
		return nil, errDirectoryChanged
	}
	return dir.ReadDir(limit)
}

var errDirectoryChanged = errors.New("directory changed during scan")

type Rules []rule

type rule struct {
	pattern, base    string
	dirOnly, include bool
}

// InDir extends the inherited rules with the local .gitignore. Fail closed on unsafe files.
func (inherited Rules) InDir(root *os.Root, dir string) (Rules, bool) {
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
		rules = append(rules, rule{line, base, dirOnly, include})
	}
	return rules, true
}

// A **/ component can consume zero or more directories. Retry only the
// most recent one, so repeated wildcards never branch recursively.
func matchPath(pattern, name string) bool {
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

var sensitiveName = regexp.MustCompile(`(^|[^a-z])(secrets?|credentials?|passwords?|tokens?|(api|private)[_ -]?keys?|service[_ -]?account)([^a-z]|$)`)

// SensitiveName reports whether a single file or directory name suggests credentials.
func SensitiveName(name string) bool {
	name = strings.ToLower(name)
	switch name {
	case "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa":
		return true
	}
	switch filepath.Ext(name) {
	case ".env", ".key", ".pem", ".p12", ".pfx", ".jks", ".keystore", ".kdbx":
		return true
	}
	return sensitiveName.MatchString(name)
}

func (rules Rules) Skip(entry os.DirEntry, path string) bool {
	name := strings.ToLower(entry.Name())
	if strings.HasPrefix(name, ".") || !entry.IsDir() && !entry.Type().IsRegular() {
		return true
	}
	if name == "node_modules" || name == "__pycache__" || SensitiveName(name) {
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
		if matchPath(rule.pattern, target) {
			return !rule.include
		}
	}
	return false
}
