package tools

import (
	"bufio"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/pmezard/go-difflib/difflib"
	"golang.org/x/text/cases"
)

const (
	maxReadBytes = 200000
	// Match the chat input limit for image attachments.
	maxReadImageBytes = 100 * 1024 * 1024
	editDiffMaxLines  = 200
	// Skip diff generation for large inputs even when the edit itself fits.
	editDiffMaxBytes = 1 << 20
)

type Read struct {
	Outputs *ShellOutputs
}

func (r *Read) Name() string {
	return "read"
}

func (r *Read) Description() string {
	return "Read a text file in the working directory or a command output log from this session. When the model supports images, image files (png, jpeg, webp) are returned as image data the model can see."
}

func (r *Read) Schema() api.ToolFunction {
	props := api.NewToolPropertiesMap()
	props.Set("path", api.ToolProperty{
		Type:        api.PropertyType{"string"},
		Description: "Relative or absolute path inside the working directory, or the exact log path returned by a shell command.",
	})
	props.Set("start", api.ToolProperty{
		Type:        api.PropertyType{"integer"},
		Description: "Optional 1-based line to start reading from.",
	})
	props.Set("end", api.ToolProperty{
		Type:        api.PropertyType{"integer"},
		Description: "Optional 1-based inclusive line to stop reading at.",
	})
	return api.ToolFunction{
		Name:        r.Name(),
		Description: r.Description(),
		Parameters: api.ToolFunctionParameters{
			Type:       "object",
			Properties: props,
			Required:   []string{"path"},
		},
	}
}

func (r *Read) RequiresApproval(args map[string]any, workingDir string) bool {
	path, _ := args["path"].(string)
	if log, err := r.Outputs.reader(path); log != nil || err != nil {
		return err != nil
	}
	if strings.TrimSpace(path) == "" {
		return true
	}
	if !filepath.IsAbs(path) {
		path = filepath.Join(workingDir, path)
	}
	target, err := filepath.EvalSymlinks(path)
	if err != nil || sensitivePath(target) {
		return true
	}
	root, err := filepath.EvalSymlinks(workingDir)
	if err != nil {
		return true
	}
	rel, err := filepath.Rel(root, target)
	return err != nil || !filepath.IsLocal(rel)
}

var sensitivePathNames = []string{
	".env", ".env.*", ".netrc", ".npmrc", ".pypirc", ".git-credentials",
	"*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_dsa*", "id_ecdsa*",
	"id_ed25519*", "credentials", "credentials.*", "*.kdbx",
}

var sensitiveDirNames = map[string]bool{".ssh": true, ".aws": true, ".gnupg": true, ".kube": true, ".docker": true}

var (
	protectedEditNames = []string{
		"agents.md", "claude.md", "gemini.md", ".mcp.json", ".claude.json",
		".gitconfig", ".gitmodules", ".envrc", ".ripgreprc", "*profile.ps1",
		".bashrc", ".bash_profile", ".bash_login", ".bash_aliases", ".bash_logout",
		".zshrc", ".zprofile", ".zshenv", ".zlogin", ".zlogout", ".profile",
		".yarnrc", ".yarnrc.yml", ".pnp.cjs", ".pnp.loader.mjs", ".pnpmfile.cjs", "bunfig.toml", ".bunfig.toml",
		".bazelrc", ".bazelversion", ".bazeliskrc", "gradle-wrapper.properties", "maven-wrapper.properties",
		".pre-commit-config.yaml", "lefthook.yml", "lefthook.yaml", ".lefthook.yml", ".lefthook.yaml",
		".devcontainer.json", "pyrightconfig.json",
	}
	protectedEditDirs = map[string]bool{
		".git": true, ".config/git": true, ".husky": true,
		".agents": true, ".ollama": true, ".claude": true,
		".vscode": true, ".idea": true, ".devcontainer": true,
		".cargo": true, ".yarn": true, ".mvn": true,
		"launchagents": true, "launchdaemons": true, "start menu": true, "autostart": true,
	}
)

func sensitivePath(path string) bool {
	return matchesPath(path, sensitivePathNames, sensitiveDirNames)
}

func protectedEdit(path string) bool {
	// Claude Code keeps whole checkouts here, not settings.
	path = strings.ReplaceAll(filepath.ToSlash(path), "/.claude/worktrees/", "/")
	return matchesPath(path, protectedEditNames, protectedEditDirs)
}

func matchesPath(path string, names []string, dirs map[string]bool) bool {
	parts := strings.FieldsFunc(cases.Fold().String(path), func(r rune) bool { return r == '/' || r == '\\' })
	if len(parts) == 0 {
		return false
	}
	for i, part := range parts {
		if dirs[part] || i > 0 && dirs[parts[i-1]+"/"+part] {
			return true
		}
	}
	base := parts[len(parts)-1]
	for _, pattern := range names {
		if ok, _ := filepath.Match(pattern, base); ok {
			return true
		}
	}
	return false
}

func (r *Read) ApprovalScopeIn(args map[string]any, workingDir string) string {
	path, _ := args["path"].(string)
	return fileApprovalScope(r.Name(), workingDir, path, true)
}

func (r *Read) Execute(ctx context.Context, toolCtx agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	path, err := agent.RequiredStringArg(args, "path")
	if err != nil {
		return agent.ToolResult{}, err
	}

	log, err := r.Outputs.reader(path)
	if err != nil {
		return agent.ToolResult{}, err
	}
	if log != nil {
		return readText(ctx, log, path, log.Size(), args)
	}
	file, info, err := openRegularFile(toolCtx.WorkingDir, path, true)
	if err != nil {
		return agent.ToolResult{}, err
	}
	defer file.Close()

	imageKind, err := sniffImageKind(file)
	if err != nil {
		return agent.ToolResult{}, err
	}
	if imageKind != "" {
		return readImageResult(toolCtx, file, path, imageKind, info.Size(), args)
	}
	return readText(ctx, file, path, info.Size(), args)
}

func readText(ctx context.Context, file io.Reader, path string, size int64, args map[string]any) (agent.ToolResult, error) {
	selection, err := readSelectionFromArgs(args)
	if err != nil {
		return agent.ToolResult{}, err
	}
	if !selection.enabled && size > maxReadBytes {
		return agent.ToolResult{}, fmt.Errorf("%s is too large to read (%d bytes)", path, size)
	}

	select {
	case <-ctx.Done():
		return agent.ToolResult{}, ctx.Err()
	default:
	}

	var content string
	if selection.enabled {
		content, err = readLineSelection(ctx, file, selection)
	} else {
		var contentBytes []byte
		contentBytes, err = readAllWithinLimit(file, maxReadBytes)
		content = string(contentBytes)
	}
	if err != nil {
		return agent.ToolResult{}, err
	}
	return agent.ToolResult{Content: content}, nil
}

func readImageResult(toolCtx agent.ToolContext, file *os.File, path, kind string, size int64, args map[string]any) (agent.ToolResult, error) {
	selection, err := readSelectionFromArgs(args)
	if err != nil {
		return agent.ToolResult{}, err
	}
	if selection.enabled {
		return agent.ToolResult{}, fmt.Errorf("line ranges are not supported for image files")
	}
	if !toolCtx.SupportsImages {
		return agent.ToolResult{}, fmt.Errorf("%s is an image (%s) but the current model does not support image input", path, kind)
	}
	if size > maxReadImageBytes {
		return agent.ToolResult{}, fmt.Errorf("%s is too large to read (%d bytes)", path, size)
	}
	data, err := readAllWithinLimit(file, maxReadImageBytes)
	if err != nil {
		return agent.ToolResult{}, err
	}
	return agent.ToolResult{
		Content: fmt.Sprintf("[%s image, %d bytes, attached to this message]", kind, len(data)),
		Images:  []api.ImageData{data},
	}, nil
}

var readImageKinds = map[string]string{
	"image/jpeg": "JPEG",
	"image/png":  "PNG",
	"image/webp": "WEBP",
}

func sniffImageKind(file *os.File) (string, error) {
	buf := make([]byte, 512)
	n, err := file.Read(buf)
	if err != nil && err != io.EOF {
		return "", err
	}
	if _, err := file.Seek(0, io.SeekStart); err != nil {
		return "", err
	}
	return readImageKinds[http.DetectContentType(buf[:n])], nil
}

var windowsAlias = regexp.MustCompile(`[. ]$|~[0-9]`)

type projectEdit struct{}

func (projectEdit) RequiresApproval(map[string]any, string) bool { return true }

func (projectEdit) IsProjectEdit(args map[string]any, workingDir string) bool {
	path, _ := args["path"].(string)
	rel, err := cleanRelativePath(path)
	if err != nil || !filepath.IsLocal(rel) {
		return false
	}
	root, err := openWorkingRoot(workingDir)
	if err != nil {
		return false
	}
	defer root.Close()
	full := filepath.Join(root.Name(), rel)
	if holdsHome, err := ContainsHome(root.Name()); err != nil || holdsHome || sensitivePath(full) || protectedEdit(full) {
		return false
	}

	var current string
	for part := range strings.SplitSeq(rel, string(filepath.Separator)) {
		if windowsAlias.MatchString(part) {
			return false
		}
		current = filepath.Join(current, part)
		info, err := root.Lstat(current)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return false
		}
		if current == rel {
			return info.Mode().IsRegular()
		}
		if !info.IsDir() {
			return false
		}
	}
	return true
}

// ContainsHome reports whether dir is the home folder or a folder above it.
func ContainsHome(dir string) (bool, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return false, err
	}
	info, err := os.Stat(dir)
	if err != nil {
		return false, err
	}
	if home, err = canonicalPath(home); err != nil {
		return false, err
	}
	for {
		if parent, err := os.Stat(home); err == nil && os.SameFile(info, parent) {
			return true, nil
		}
		next := filepath.Dir(home)
		if next == home {
			return false, nil
		}
		home = next
	}
}

type Edit struct{ projectEdit }

func (e *Edit) Name() string {
	return "edit"
}

func (e *Edit) Description() string {
	return "Edit a text file in the current working directory by replacing exact text. Pass multiple edits to change separate parts of the file in one call."
}

func (e *Edit) Schema() api.ToolFunction {
	editProps := api.NewToolPropertiesMap()
	editProps.Set("old_text", api.ToolProperty{
		Type:        api.PropertyType{"string"},
		Description: "Exact text for one targeted replacement. Must match the original file exactly once and must not overlap with any other edit's old_text.",
	})
	editProps.Set("new_text", api.ToolProperty{
		Type:        api.PropertyType{"string"},
		Description: "Replacement text for this targeted edit.",
	})

	props := api.NewToolPropertiesMap()
	props.Set("path", api.ToolProperty{
		Type:        api.PropertyType{"string"},
		Description: "Path to the file to edit, relative to the working directory.",
	})
	props.Set("edits", api.ToolProperty{
		Type: api.PropertyType{"array"},
		Items: api.ToolProperty{
			Type:       api.PropertyType{"object"},
			Properties: editProps,
			Required:   []string{"old_text", "new_text"},
		},
		Description: "One or more exact-text replacements. Each is matched against the original file, not against the output of earlier edits. Keep old_text as small as possible while still unique in the file; merge changes to the same or adjacent lines into a single edit.",
	})
	props.Set("replace_all", api.ToolProperty{
		Type:        api.PropertyType{"boolean"},
		Description: "Replace every occurrence. Defaults to false; only applies when a single edit is provided.",
	})
	return api.ToolFunction{
		Name:        e.Name(),
		Description: e.Description(),
		Parameters: api.ToolFunctionParameters{
			Type:       "object",
			Properties: props,
			Required:   []string{"path", "edits"},
		},
	}
}

func (e *Edit) ApprovalScopeIn(args map[string]any, workingDir string) string {
	path, _ := args["path"].(string)
	return fileApprovalScope(e.Name(), workingDir, path, false)
}

func (e *Edit) Execute(ctx context.Context, toolCtx agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	path, err := agent.RequiredStringArg(args, "path")
	if err != nil {
		return agent.ToolResult{}, err
	}

	edits, replaceAll, err := parseEditArgs(args)
	if err != nil {
		return agent.ToolResult{}, err
	}

	if err := rejectFinalSymlink(toolCtx.WorkingDir, path); err != nil {
		return agent.ToolResult{}, err
	}

	file, info, err := openRegularFile(toolCtx.WorkingDir, path, false)
	if err != nil {
		return agent.ToolResult{}, err
	}
	if info.Size() > maxReadBytes {
		file.Close()
		return agent.ToolResult{}, fmt.Errorf("%s is too large to edit (%d bytes)", path, info.Size())
	}

	select {
	case <-ctx.Done():
		file.Close()
		return agent.ToolResult{}, ctx.Err()
	default:
	}

	contentBytes, err := readAllWithinLimit(file, maxReadBytes)
	if closeErr := file.Close(); err == nil && closeErr != nil {
		err = closeErr
	}
	if err != nil {
		return agent.ToolResult{}, err
	}
	content := string(contentBytes)

	var updated string
	replacements := 0
	if replaceAll {
		matches := strings.Count(content, edits[0].OldText)
		if matches == 0 {
			return agent.ToolResult{}, fmt.Errorf("old_text was not found in %s", path)
		}
		updated = strings.ReplaceAll(content, edits[0].OldText, edits[0].NewText)
		replacements = matches
	} else {
		// Match edits against the original content so their target ranges are unambiguous.
		matched := make([]editMatch, 0, len(edits))
		for i, edit := range edits {
			offset := strings.Index(content, edit.OldText)
			if offset < 0 {
				return agent.ToolResult{}, editNotFoundError(path, i, len(edits))
			}
			// Count skips overlapping matches, e.g. "aba" in "ababa".
			if strings.Contains(content[offset+1:], edit.OldText) {
				return agent.ToolResult{}, editAmbiguousError(path, i, len(edits), strings.Count(content, edit.OldText))
			}
			matched = append(matched, editMatch{
				editIndex: i,
				offset:    offset,
				length:    len(edit.OldText),
				newText:   edit.NewText,
			})
			replacements++
		}

		slices.SortFunc(matched, func(a, b editMatch) int { return cmp.Compare(a.offset, b.offset) })
		for i := 1; i < len(matched); i++ {
			prev, cur := matched[i-1], matched[i]
			if prev.offset+prev.length > cur.offset {
				return agent.ToolResult{}, fmt.Errorf("edits[%d] and edits[%d] overlap in %s; merge them into one edit or target disjoint text", prev.editIndex, cur.editIndex, path)
			}
		}

		// Apply from the end of the file backwards so earlier offsets stay valid.
		updated = content
		for i := len(matched) - 1; i >= 0; i-- {
			m := matched[i]
			updated = updated[:m.offset] + m.newText + updated[m.offset+m.length:]
		}
	}

	if updated == content {
		return agent.ToolResult{}, fmt.Errorf("edit produced no changes in %s; replacement text is identical to the original", path)
	}
	if len(updated) > maxReadBytes {
		return agent.ToolResult{}, fmt.Errorf("edited content is too large (%d bytes)", len(updated))
	}

	if err := writeFileAtomic(toolCtx.WorkingDir, path, []byte(updated), info.Mode().Perm()); err != nil {
		return agent.ToolResult{}, err
	}

	message := fmt.Sprintf("Updated %s (%d edit%s, %d replacement%s).", path, len(edits), plural(len(edits)), replacements, plural(replacements))
	if diff := editUnifiedDiff(path, content, updated); diff != "" {
		message += "\n" + diff
	}
	return agent.ToolResult{Content: message}, nil
}

type editReplacement struct {
	OldText string
	NewText string
}

type editMatch struct {
	editIndex int
	offset    int
	length    int
	newText   string
}

func parseEditArgs(args map[string]any) ([]editReplacement, bool, error) {
	replaceAll, _ := agent.OptionalBoolArg(args, "replace_all")

	var edits []editReplacement
	if raw, ok := args["edits"]; ok {
		parsed, err := parseEditArray(raw)
		if err != nil {
			return nil, false, err
		}
		edits = parsed
	}

	// Fold a legacy top-level old_text/new_text pair into edits.
	if oldText, ok := args["old_text"].(string); ok {
		newText, ok := args["new_text"].(string)
		if !ok {
			return nil, false, fmt.Errorf("new_text parameter is required")
		}
		edits = append(edits, editReplacement{OldText: oldText, NewText: newText})
	}

	if len(edits) == 0 {
		return nil, false, fmt.Errorf("edits parameter is required")
	}
	for i, edit := range edits {
		if edit.OldText == "" {
			if len(edits) == 1 {
				return nil, false, fmt.Errorf("old_text parameter is required")
			}
			return nil, false, fmt.Errorf("edits[%d].old_text must not be empty", i)
		}
	}
	if replaceAll && len(edits) != 1 {
		return nil, false, fmt.Errorf("replace_all only applies to a single edit")
	}
	return edits, replaceAll, nil
}

func parseEditArray(raw any) ([]editReplacement, error) {
	if s, ok := raw.(string); ok {
		// Some models serialize array arguments as a JSON string.
		if err := json.Unmarshal([]byte(s), &raw); err != nil {
			return nil, fmt.Errorf("edits must be an array of {old_text, new_text} objects")
		}
	}
	items, ok := raw.([]any)
	if !ok {
		return nil, fmt.Errorf("edits must be an array of {old_text, new_text} objects")
	}

	edits := make([]editReplacement, 0, len(items))
	for i, item := range items {
		entry, ok := item.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("edits[%d] must be an object with old_text and new_text", i)
		}
		oldText, oldOK := editTextArg(entry, "old_text", "oldText")
		newText, newOK := editTextArg(entry, "new_text", "newText")
		if !oldOK || !newOK {
			return nil, fmt.Errorf("edits[%d] must be an object with old_text and new_text", i)
		}
		edits = append(edits, editReplacement{OldText: oldText, NewText: newText})
	}
	return edits, nil
}

func editTextArg(entry map[string]any, keys ...string) (string, bool) {
	for _, key := range keys {
		if value, ok := entry[key].(string); ok {
			return value, true
		}
	}
	return "", false
}

func editNotFoundError(path string, editIndex, totalEdits int) error {
	if totalEdits == 1 {
		return fmt.Errorf("old_text was not found in %s", path)
	}
	return fmt.Errorf("edits[%d].old_text was not found in %s", editIndex, path)
}

func editAmbiguousError(path string, editIndex, totalEdits, occurrences int) error {
	if occurrences == 1 {
		return fmt.Errorf("edits[%d].old_text has overlapping matches in %s, provide more surrounding context", editIndex, path)
	}
	if totalEdits == 1 {
		return fmt.Errorf("old_text matched %d times in %s; set replace_all to true to replace every match", occurrences, path)
	}
	return fmt.Errorf("edits[%d].old_text matched %d times in %s; each edit must match exactly once, so provide more surrounding context", editIndex, occurrences, path)
}

func editUnifiedDiff(path, original, updated string) string {
	if len(original) > editDiffMaxBytes || len(updated) > editDiffMaxBytes {
		return ""
	}
	text, err := difflib.GetUnifiedDiffString(difflib.UnifiedDiff{
		A:        diffLines(original),
		B:        diffLines(updated),
		FromFile: "a/" + path,
		ToFile:   "b/" + path,
		Context:  3,
	})
	if err != nil || text == "" {
		return ""
	}
	return truncateUnifiedDiff(text, editDiffMaxLines)
}

// A trailing newline must not introduce a phantom line into the diff.
func diffLines(s string) []string {
	lines := strings.SplitAfter(s, "\n")
	if len(lines) == 0 {
		return lines
	}
	if last := len(lines) - 1; lines[last] == "" {
		return lines[:last]
	} else if !strings.HasSuffix(lines[last], "\n") {
		lines[last] += "\n"
	}
	return lines
}

func truncateUnifiedDiff(text string, maxLines int) string {
	lines := strings.Split(strings.TrimSuffix(text, "\n"), "\n")
	if len(lines) <= maxLines {
		return text
	}

	header, hunks := unifiedDiffHunks(lines)
	remaining := maxLines - 1 // reserve a line for the elision note
	remaining -= len(header)

	lead := 0
	for lead < len(hunks) && len(hunks[lead]) <= remaining {
		remaining -= len(hunks[lead])
		lead++
	}
	tail := len(hunks)
	for tail > lead && len(hunks[tail-1]) <= remaining {
		remaining -= len(hunks[tail-1])
		tail--
	}

	elided := 0
	for _, hunk := range hunks[lead:tail] {
		elided += len(hunk)
	}
	var trimmed []string
	if lead == 0 && tail == len(hunks) {
		// Not even the first hunk fits; keep its opening lines so some detail
		// survives a single huge rewrite.
		if candidate, ok := trimHunk(hunks[0], remaining); ok {
			trimmed = candidate
			elided -= len(trimmed)
		}
	}

	var out strings.Builder
	for _, line := range header {
		out.WriteString(line)
		out.WriteByte('\n')
	}
	for _, hunk := range hunks[:lead] {
		for _, line := range hunk {
			out.WriteString(line)
			out.WriteByte('\n')
		}
	}
	for _, line := range trimmed {
		out.WriteString(line)
		out.WriteByte('\n')
	}
	out.WriteString(fmt.Sprintf("... [%d diff lines elided] ...\n", elided))
	for _, hunk := range hunks[tail:] {
		for _, line := range hunk {
			out.WriteString(line)
			out.WriteByte('\n')
		}
	}
	return out.String()
}

func unifiedDiffHunks(lines []string) (header []string, hunks [][]string) {
	var hunk []string
	for _, line := range lines {
		if strings.HasPrefix(line, "@@ ") {
			if hunk != nil {
				hunks = append(hunks, hunk)
			}
			hunk = []string{line}
			continue
		}
		if hunk != nil {
			hunk = append(hunk, line)
		} else {
			header = append(header, line)
		}
	}
	if hunk != nil {
		hunks = append(hunks, hunk)
	}
	return header, hunks
}

// Recompute the range counts so the shortened hunk stays parseable.
func trimHunk(hunk []string, lineLimit int) ([]string, bool) {
	if lineLimit <= 1 || len(hunk) <= lineLimit {
		return nil, false
	}
	body := hunk[1:lineLimit]
	oldShown, newShown := 0, 0
	for _, line := range body {
		switch line[0] {
		case ' ':
			oldShown++
			newShown++
		case '-':
			oldShown++
		case '+':
			newShown++
		}
	}
	header, ok := rewriteHunkRange(hunk[0], oldShown, newShown)
	if !ok {
		return nil, false
	}
	return append([]string{header}, body...), true
}

func rewriteHunkRange(header string, oldCount, newCount int) (string, bool) {
	rest, ok := strings.CutPrefix(header, "@@ -")
	if !ok {
		return "", false
	}
	var oldStart, newStart int
	oldStart, rest, ok = parseHunkRange(rest)
	if !ok {
		return "", false
	}
	rest, ok = strings.CutPrefix(rest, " +")
	if !ok {
		return "", false
	}
	newStart, rest, ok = parseHunkRange(rest)
	if !ok {
		return "", false
	}
	if !strings.HasPrefix(rest, " @@") {
		return "", false
	}
	return fmt.Sprintf("@@ -%d,%d +%d,%d @@", oldStart, oldCount, newStart, newCount), true
}

func parseHunkRange(s string) (int, string, bool) {
	start, rest, ok := scanInt(s)
	if !ok {
		return 0, s, false
	}
	if countPart, found := strings.CutPrefix(rest, ","); found {
		_, next, ok := scanInt(countPart)
		if !ok {
			return 0, s, false
		}
		rest = next
	}
	return start, rest, true
}

func scanInt(s string) (int, string, bool) {
	end := 0
	for end < len(s) && s[end] >= '0' && s[end] <= '9' {
		end++
	}
	if end == 0 {
		return 0, s, false
	}
	n, err := strconv.Atoi(s[:end])
	if err != nil {
		return 0, s, false
	}
	return n, s[end:], true
}

func cleanRelativePath(path string) (string, error) {
	if strings.TrimSpace(path) == "" {
		return "", fmt.Errorf("path parameter is required")
	}
	if filepath.IsAbs(path) {
		return "", fmt.Errorf("absolute paths are not allowed")
	}
	cleaned := filepath.Clean(path)
	if cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, ".."+string(os.PathSeparator)) {
		return "", fmt.Errorf("path escapes working directory")
	}
	return cleaned, nil
}

// Accept absolute paths within the working directory and reject escapes.
func resolveWithinWorkingDir(workingDir, path string) (string, error) {
	if strings.TrimSpace(path) == "" {
		return "", fmt.Errorf("path parameter is required")
	}
	if !filepath.IsAbs(path) {
		return cleanRelativePath(path)
	}

	root, err := workingDirAbs(workingDir)
	if err != nil {
		return "", err
	}
	cleaned := filepath.Clean(path)
	parent, base := filepath.Dir(cleaned), filepath.Base(cleaned)
	// Resolve the parent only: a symlink in the final component must stay
	// visible so regularRootFileInfo can reject it.
	canonicalParent, err := canonicalPath(parent)
	if err != nil {
		return "", err
	}
	rel, err := filepath.Rel(root, filepath.Join(canonicalParent, base))
	if err != nil || filepath.IsAbs(rel) || rel == ".." ||
		strings.HasPrefix(rel, ".."+string(os.PathSeparator)) {
		return "", fmt.Errorf("path escapes working directory")
	}
	return rel, nil
}

func resolveToolPath(workingDir, path string, allowAbsolute bool) (string, error) {
	if !allowAbsolute {
		return cleanRelativePath(path)
	}
	return resolveWithinWorkingDir(workingDir, path)
}

// fileApprovalScope keys approval to the resolved target path, so "always
// allow" on one file does not grant access to the rest of the tree.
func fileApprovalScope(toolName, workingDir, path string, allowAbsolute bool) string {
	root, err := workingDirAbs(workingDir)
	if err != nil {
		return ""
	}
	rel, err := resolveToolPath(workingDir, path, allowAbsolute)
	if err != nil {
		return ""
	}
	return toolName + "\x00" + filepath.Join(root, rel)
}

func openRegularFile(workingDir, path string, allowAbsolute bool) (*os.File, os.FileInfo, error) {
	rel, err := resolveToolPath(workingDir, path, allowAbsolute)
	if err != nil {
		return nil, nil, err
	}
	root, err := openWorkingRoot(workingDir)
	if err != nil {
		return nil, nil, err
	}
	defer root.Close()

	if _, err := regularRootFileInfo(root, rel, path); err != nil {
		return nil, nil, err
	}
	file, err := root.Open(rel)
	if err != nil {
		return nil, nil, rootPathError(err)
	}
	info, err := file.Stat()
	if err != nil {
		file.Close()
		return nil, nil, err
	}
	if err := rejectNonRegularFile(path, info); err != nil {
		file.Close()
		return nil, nil, err
	}
	return file, info, nil
}

func regularRootFileInfo(root *os.Root, rel, path string) (os.FileInfo, error) {
	info, err := root.Lstat(rel)
	if err != nil {
		return nil, rootPathError(err)
	}
	// Require the final path component to name the file itself, even for symlinks within the root.
	if info.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("%s is a symlink; read the target file directly", path)
	}
	if err := rejectNonRegularFile(path, info); err != nil {
		return nil, err
	}
	return info, nil
}

func rejectNonRegularFile(path string, info os.FileInfo) error {
	if info.IsDir() {
		return fmt.Errorf("%s is a directory", path)
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("%s is not a regular file", path)
	}
	return nil
}

func writeFileAtomic(workingDir, path string, data []byte, perm os.FileMode) error {
	rel, err := cleanRelativePath(path)
	if err != nil {
		return err
	}
	root, err := openWorkingRoot(workingDir)
	if err != nil {
		return err
	}
	defer root.Close()
	if err := rejectRootFinalSymlink(root, rel, path); err != nil {
		return err
	}

	return writeRootFileAtomic(root, rel, data, perm)
}

func writeRootFileAtomic(root *os.Root, rel string, data []byte, perm os.FileMode) error {
	parent, name := filepath.Split(rel)
	tmpBase := fmt.Sprintf(".%s.ollama-tmp-%d", name, os.Getpid())
	for i := 0; ; i++ {
		candidateName := tmpBase
		if i > 0 {
			candidateName = fmt.Sprintf("%s-%d", tmpBase, i)
		}
		candidate := filepath.Join(parent, candidateName)
		file, err := root.OpenFile(candidate, os.O_WRONLY|os.O_CREATE|os.O_EXCL, perm)
		if os.IsExist(err) {
			continue
		}
		if err != nil {
			return rootPathError(err)
		}
		if err := file.Chmod(perm); err != nil {
			closeErr := file.Close()
			_ = root.Remove(candidate)
			if closeErr != nil {
				return closeErr
			}
			return err
		}
		writeErr := writeAllAndSync(file, data)
		closeErr := file.Close()
		if writeErr != nil || closeErr != nil {
			_ = root.Remove(candidate)
			if writeErr != nil {
				return writeErr
			}
			return closeErr
		}
		if err := root.Rename(candidate, rel); err != nil {
			_ = root.Remove(candidate)
			return rootPathError(err)
		}
		return nil
	}
}

func rejectFinalSymlink(workingDir, path string) error {
	rel, err := cleanRelativePath(path)
	if err != nil {
		return err
	}
	root, err := openWorkingRoot(workingDir)
	if err != nil {
		return err
	}
	defer root.Close()
	return rejectRootFinalSymlink(root, rel, path)
}

func rejectRootFinalSymlink(root *os.Root, rel, path string) error {
	info, err := root.Lstat(rel)
	if err != nil {
		return rootPathError(err)
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return fmt.Errorf("%s is a symlink; edit the target file directly", path)
	}
	return nil
}

func rootPathError(err error) error {
	if err != nil && strings.Contains(err.Error(), "path escapes") {
		return fmt.Errorf("path escapes working directory")
	}
	return err
}

func openWorkingRoot(workingDir string) (*os.Root, error) {
	base, err := workingDirAbs(workingDir)
	if err != nil {
		return nil, err
	}
	return os.OpenRoot(base)
}

func writeAllAndSync(file *os.File, data []byte) error {
	if _, err := file.Write(data); err != nil {
		return err
	}
	return file.Sync()
}

func readAllWithinLimit(reader io.Reader, limit int) ([]byte, error) {
	if limit < 0 {
		limit = 0
	}
	content, err := io.ReadAll(io.LimitReader(reader, int64(limit)+1))
	if err != nil {
		return nil, err
	}
	if len(content) > limit {
		return nil, fmt.Errorf("content is too large (%d byte limit)", limit)
	}
	return content, nil
}

func workingDirAbs(workingDir string) (string, error) {
	base := workingDir
	if base == "" {
		var err error
		base, err = os.Getwd()
		if err != nil {
			return "", err
		}
	}
	return canonicalPath(base)
}

func canonicalPath(path string) (string, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err == nil {
		return resolved, nil
	}
	return abs, nil
}

type readSelection struct {
	enabled bool
	start   int
	end     int
}

func readSelectionFromArgs(args map[string]any) (readSelection, error) {
	selection := readSelection{start: 1}

	if start, ok, err := agent.OptionalIntArg(args, "start"); err != nil {
		return readSelection{}, err
	} else if ok {
		selection.enabled = true
		selection.start = start
	}
	if end, ok, err := agent.OptionalIntArg(args, "end"); err != nil {
		return readSelection{}, err
	} else if ok {
		if end < 1 {
			return readSelection{}, fmt.Errorf("end must be greater than 0")
		}
		selection.enabled = true
		selection.end = end
	}

	if !selection.enabled {
		return selection, nil
	}
	if selection.start < 1 {
		return readSelection{}, fmt.Errorf("start must be greater than 0")
	}
	if selection.end > 0 && selection.end < selection.start {
		return readSelection{}, fmt.Errorf("end must be greater than or equal to start")
	}
	return selection, nil
}

func readLineSelection(ctx context.Context, r io.Reader, selection readSelection) (string, error) {
	reader := bufio.NewReader(r)
	var b strings.Builder
	for lineNo := 1; ; {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		line, err := reader.ReadSlice('\n')
		if lineNo >= selection.start && (selection.end == 0 || lineNo <= selection.end) {
			if b.Len()+len(line) > maxReadBytes {
				return "", fmt.Errorf("selected content is too large (%d byte limit)", maxReadBytes)
			}
			b.Write(line)
		}
		if err != nil {
			if err == bufio.ErrBufferFull {
				continue
			}
			if err == io.EOF {
				break
			}
			return "", err
		}
		if selection.end > 0 && lineNo >= selection.end {
			break
		}
		lineNo++
	}
	return b.String(), nil
}

func plural(n int) string {
	if n == 1 {
		return ""
	}
	return "s"
}
