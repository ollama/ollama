package tools

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/fileedit"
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

type fileTool struct{}

const externalFilePrefix = "external\x00"

func (fileTool) RequiresUserApproval(scope string) bool {
	return strings.HasPrefix(scope, externalFilePrefix)
}

const filePathDescription = "Relative or absolute file path. Access outside the working directory requires approval."

type Read struct {
	fileTool
	Outputs *ShellOutputs
}

func (r *Read) Name() string {
	return "read"
}

func (r *Read) Description() string {
	return "Read a text file or a command output log from this session. When the model supports images, image files (png, jpeg, webp) are returned as image data the model can see."
}

func (r *Read) Schema() api.ToolFunction {
	props := api.NewToolPropertiesMap()
	props.Set("path", api.ToolProperty{
		Type:        api.PropertyType{"string"},
		Description: filePathDescription + " For a shell command log, use the exact path returned by the command.",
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
	file, err := resolveToolPath(workingDir, path)
	if err != nil || file.external {
		return true
	}
	target, err := filepath.EvalSymlinks(filepath.Join(file.root, file.rel))
	if err != nil || sensitivePath(target) {
		return true
	}
	rel, err := filepath.Rel(file.root, target)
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

// worktreeDir is where Claude Code and the Ollama app keep whole checkouts, not
// settings.
var worktreeDir = regexp.MustCompile(`/\.(?:claude|ollama)/worktrees/([^/]+/)`)

// ProtectedEdit reports whether path names a file or directory whose changes
// can affect how other programs run, such as Git settings, shell profiles, or
// agent instructions.
func ProtectedEdit(path string) bool {
	path = worktreeDir.ReplaceAllString(filepath.ToSlash(path), "/$1")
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
	return fileApprovalScope(r.Name(), workingDir, path)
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
	root, rel, err := openFileRoot(toolCtx, r.Name(), path, false)
	if err != nil {
		return agent.ToolResult{}, err
	}
	defer root.Close()
	file, info, err := openRegularFile(root, rel, path)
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

type projectEdit struct{ fileTool }

func (projectEdit) RequiresApproval(map[string]any, string) bool { return true }

func (projectEdit) IsProjectEdit(args map[string]any, workingDir string) bool {
	path, _ := args["path"].(string)
	rel, err := cleanFilePath(path)
	if err != nil || !filepath.IsLocal(rel) {
		return false
	}
	root, err := openWorkingRoot(workingDir)
	if err != nil {
		return false
	}
	defer root.Close()
	full := filepath.Join(root.Name(), rel)
	if holdsHome, err := ContainsHome(root.Name()); err != nil || holdsHome || sensitivePath(full) || ProtectedEdit(full) {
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
	return "Edit a text file by replacing exact text. Pass multiple edits to change separate parts of the file in one call."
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
		Description: filePathDescription,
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
	return fileApprovalScope(e.Name(), workingDir, path)
}

func (e *Edit) Execute(ctx context.Context, toolCtx agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	path, err := agent.RequiredStringArg(args, "path")
	if err != nil {
		return agent.ToolResult{}, err
	}

	plan, err := fileedit.Parse(args)
	if err != nil {
		return agent.ToolResult{}, err
	}

	root, rel, err := openFileRoot(toolCtx, e.Name(), path, false)
	if err != nil {
		return agent.ToolResult{}, err
	}
	defer root.Close()

	file, info, err := openRegularFile(root, rel, path)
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

	updated, replacements, err := plan.Apply(path, content, maxReadBytes)
	if err != nil {
		return agent.ToolResult{}, err
	}

	if err := rejectRootFinalSymlink(root, rel, path); err != nil {
		return agent.ToolResult{}, err
	}
	if err := writeRootFileAtomic(root, rel, []byte(updated), info.Mode().Perm()); err != nil {
		return agent.ToolResult{}, rootPathError(path, err)
	}

	message := fmt.Sprintf("Updated %s (%d edit%s, %d replacement%s).", path, len(plan.Edits), plural(len(plan.Edits)), replacements, plural(replacements))
	if diff := editUnifiedDiff(path, content, updated); diff != "" {
		message += "\n" + diff
	}
	return agent.ToolResult{Content: message}, nil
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

func cleanFilePath(path string) (string, error) {
	if strings.TrimSpace(path) == "" {
		return "", fmt.Errorf("path parameter is required")
	}
	if rest, ok := strings.CutPrefix(path, "~"); ok && (rest == "" || os.IsPathSeparator(rest[0])) {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		path = filepath.Join(home, rest)
	}
	cleaned := filepath.Clean(path)
	if cleaned == "." || cleaned == ".." {
		return "", fmt.Errorf("path escapes working directory")
	}
	return cleaned, nil
}

// FileTarget is a resolved file path verified against a tool's approval scope.
// Files outside the working directory are rooted at their closest existing
// parent so a write can create missing directories after approval.
type FileTarget struct {
	root, rel string
	external  bool
}

func resolveToolPath(workingDir, path string) (FileTarget, error) {
	root, err := workingDirAbs(workingDir)
	if err != nil {
		return FileTarget{}, err
	}
	cleaned, err := cleanFilePath(path)
	if err != nil {
		return FileTarget{}, err
	}
	// Give parent-relative paths the same approval scope as their absolute form.
	if strings.HasPrefix(cleaned, ".."+string(filepath.Separator)) {
		cleaned = filepath.Join(root, cleaned)
	}
	if !filepath.IsAbs(cleaned) {
		return FileTarget{root: root, rel: cleaned}, nil
	}

	// Leave the final component visible so regularRootFileInfo can reject symlinks.
	parent := filepath.Dir(cleaned)
	canonicalParent, err := filepath.EvalSymlinks(parent)
	for os.IsNotExist(err) && parent != filepath.Dir(parent) {
		parent = filepath.Dir(parent)
		canonicalParent, err = filepath.EvalSymlinks(parent)
	}
	if err != nil {
		return FileTarget{}, err
	}
	name, err := filepath.Rel(parent, cleaned)
	if err != nil {
		return FileTarget{}, err
	}
	rel, err := filepath.Rel(root, filepath.Join(canonicalParent, name))
	if err == nil && filepath.IsLocal(rel) {
		return FileTarget{root: root, rel: rel}, nil
	}

	// A symlink under the working directory cannot grant access elsewhere.
	// Require the caller to name the file directly.
	abs, err := filepath.Abs(workingDir)
	if err != nil {
		return FileTarget{}, err
	}
	for _, dir := range []string{abs, root} {
		if rel, err := filepath.Rel(dir, cleaned); err == nil && filepath.IsLocal(rel) {
			return FileTarget{}, errors.New("path escapes working directory")
		}
	}
	return FileTarget{root: canonicalParent, rel: name, external: true}, nil
}

func fileApprovalScope(toolName, workingDir, path string) string {
	target, err := resolveToolPath(workingDir, path)
	if err != nil {
		return ""
	}
	return target.scope(toolName)
}

func (t FileTarget) scope(toolName string) string {
	scope := toolName + "\x00" + filepath.Join(t.root, t.rel)
	if t.external {
		return externalFilePrefix + scope
	}
	return scope
}

// ApprovedFileTarget resolves path against tc and verifies it matches the
// approved scope for toolName.
func ApprovedFileTarget(tc agent.ToolContext, toolName, path string) (FileTarget, error) {
	target, err := resolveToolPath(tc.WorkingDir, path)
	if err != nil {
		return FileTarget{}, err
	}
	if target.external && tc.ApprovedScope == "" {
		return FileTarget{}, errors.New("path escapes working directory")
	}
	if tc.ApprovedScope != "" && tc.ApprovedScope != target.scope(toolName) {
		return FileTarget{}, errors.New("file target changed after approval")
	}
	return target, nil
}

// Path returns the target path, relative to the working directory when inside
// it or absolute when outside it.
func (t FileTarget) Path() string {
	if t.external {
		return filepath.Join(t.root, t.rel)
	}
	return t.rel
}

// ReadFile reopens the approved target without creating missing directories or
// following a replacement symlink, and returns its contents up to limit bytes.
func (t FileTarget) ReadFile(limit int) ([]byte, error) {
	if t.root == "" || t.rel == "" || limit < 0 {
		return nil, os.ErrInvalid
	}
	path := t.Path()
	root, rel, err := t.open(path, false)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	file, info, err := openRegularFile(root, rel, path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	if info.Size() > int64(limit) {
		return nil, fmt.Errorf("%s is too large to read (%d bytes)", path, info.Size())
	}
	return readAllWithinLimit(file, limit)
}

func (t FileTarget) open(path string, create bool) (*os.Root, string, error) {
	root, rel, err := t.openRoot(create)
	if errors.Is(err, errTargetChanged) {
		return nil, "", fmt.Errorf("%s changed while opening", path)
	}
	if err != nil {
		return nil, "", rootPathError(path, err)
	}
	return root, rel, nil
}

// Recheck the approved action and path at execution, then use the same
// directory handle for the entire operation, including atomic replacements.
// create allows write to add the directories that were missing from an
// external target when it was approved.
func openFileRoot(tc agent.ToolContext, toolName, path string, create bool) (*os.Root, string, error) {
	target, err := ApprovedFileTarget(tc, toolName, path)
	if err != nil {
		return nil, "", err
	}
	return target.open(path, create)
}

var errTargetChanged = errors.New("target changed while opening")

// openRoot returns a handle that is bound to the checked target. The scope
// comparison above trusted a canonical path, but os.OpenRoot would resolve
// that name again and follow any symlink swapped into place since. Instead,
// start at the volume root, which cannot be replaced, and open the canonical
// path one component at a time through the parent's handle, confirming each
// directory is the one just listed. A directory renamed after it was opened
// keeps serving its files through the handle.
func (t FileTarget) openRoot(create bool) (*os.Root, string, error) {
	volume := filepath.VolumeName(t.root) + string(filepath.Separator)
	root, err := os.OpenRoot(volume)
	if err != nil {
		return nil, "", err
	}
	if root, err = descendDirs(root, strings.TrimPrefix(t.root, volume), false); err != nil {
		return nil, "", err
	}
	if !t.external {
		return root, t.rel, nil
	}
	// External files are rooted at their closest existing parent. Walk the
	// remaining directories too; write may create them.
	if root, err = descendDirs(root, filepath.Dir(t.rel), create); err != nil {
		return nil, "", err
	}
	return root, filepath.Base(t.rel), nil
}

// descendDirs takes ownership of root and returns the last open directory.
func descendDirs(root *os.Root, path string, create bool) (*os.Root, error) {
	if path == "" || path == "." {
		return root, nil
	}
	for name := range strings.SplitSeq(path, string(filepath.Separator)) {
		child, err := openChildDir(root, name, create)
		root.Close()
		if err != nil {
			return nil, err
		}
		root = child
	}
	return root, nil
}

func openChildDir(parent *os.Root, name string, create bool) (*os.Root, error) {
	before, err := parent.Lstat(name)
	if create && os.IsNotExist(err) {
		if err := parent.Mkdir(name, 0o755); err != nil {
			return nil, err
		}
		before, err = parent.Lstat(name)
	}
	if err != nil {
		return nil, err
	}
	// OpenRoot follows a symlink in its final component, so reject the link
	// here rather than let the handle land in another directory.
	if before.Mode()&os.ModeSymlink != 0 {
		return nil, errTargetChanged
	}
	if !before.IsDir() {
		return nil, fmt.Errorf("%s is not a directory", name)
	}
	child, err := parent.OpenRoot(name)
	if err != nil {
		return nil, err
	}
	// A symlink swapped in after Lstat can still lead elsewhere under parent.
	// Check the opened handle before descending.
	opened, err := child.Stat(".")
	if err != nil {
		child.Close()
		return nil, err
	}
	if !os.SameFile(before, opened) {
		child.Close()
		return nil, errTargetChanged
	}
	return child, nil
}

func openRegularFile(root *os.Root, rel, path string) (*os.File, os.FileInfo, error) {
	before, err := regularRootFileInfo(root, rel, path)
	if err != nil {
		return nil, nil, err
	}
	file, err := root.Open(rel)
	if err != nil {
		return nil, nil, rootPathError(path, err)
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
	if !os.SameFile(before, info) {
		file.Close()
		return nil, nil, fmt.Errorf("%s changed while opening", path)
	}
	return file, info, nil
}

func regularRootFileInfo(root *os.Root, rel, path string) (os.FileInfo, error) {
	info, err := root.Lstat(rel)
	if err != nil {
		return nil, rootPathError(path, err)
	}
	// Require the final path component to name the file itself, even for symlinks within the root.
	if info.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("%s is a symlink. Use the target file directly", path)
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
			return err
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
			return err
		}
		return nil
	}
}

func rejectRootFinalSymlink(root *os.Root, rel, path string) error {
	info, err := root.Lstat(rel)
	if err != nil {
		return rootPathError(path, err)
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return fmt.Errorf("%s is a symlink; edit the target file directly", path)
	}
	return nil
}

// Report the requested path even when the operation used a temporary file
// or just one component of the path relative to an open directory.
func rootPathError(path string, err error) error {
	switch e := err.(type) {
	case *os.PathError:
		err = e.Err
	case *os.LinkError:
		err = e.Err
	}
	switch {
	case errors.Is(err, os.ErrNotExist):
		err = os.ErrNotExist
	case strings.Contains(err.Error(), "path escapes"):
		return fmt.Errorf("path escapes working directory")
	}
	return fmt.Errorf("%s: %w", path, err)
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
