package server

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/create"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/transfer"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/version"
)

const maxHFTreePages = 100

var (
	checkMLXRuntime = func() error {
		if err := mlx.CheckInit(); err != nil {
			return err
		}
		return mlxrunner.CheckRuntime()
	}

	hfCreateValidationOptions = func() create.MLXValidationOptions {
		return create.MLXValidationOptions{}
	}

	mkTempHFStagingDir = func() (string, error) {
		return os.MkdirTemp("", "ollama-pull-hf-*")
	}
)

type hfTreeEntry struct {
	Type string     `json:"type"`
	OID  string     `json:"oid"`
	Size int64      `json:"size"`
	Path string     `json:"path"`
	LFS  *hfLFSMeta `json:"lfs"`
}

type hfLFSMeta struct {
	OID         string `json:"oid"`
	Size        int64  `json:"size"`
	PointerSize int64  `json:"pointerSize"`
}

func (e hfTreeEntry) effectiveSize() int64 {
	if e.LFS != nil && e.LFS.Size > 0 {
		return e.LFS.Size
	}
	return e.Size
}

func (e hfTreeEntry) expectedSHA256() string {
	if e.LFS != nil && isSHA256Hex(e.LFS.OID) {
		return strings.ToLower(e.LFS.OID)
	}
	return ""
}

func isSHA256Hex(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := range len(s) {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}

func isHuggingFaceHost(host string) bool {
	if h, _, err := net.SplitHostPort(host); err == nil {
		host = h
	}
	return strings.EqualFold(host, "hf.co") || strings.EqualFold(host, "huggingface.co")
}

func isHFNonGGUFManifestError(err error) bool {
	var statusErr httpStatusError
	if !errors.As(err, &statusErr) || statusErr.StatusCode != http.StatusBadRequest {
		return false
	}
	body := strings.ToLower(statusErr.Body)
	return strings.Contains(body, "not gguf") || strings.Contains(body, "not compatible with llama.cpp")
}

func huggingFaceRevision(tag string) string {
	if tag == "" || strings.EqualFold(tag, "latest") {
		return "main"
	}
	return tag
}

func huggingFaceToken(regOpts *registryOptions) string {
	if regOpts != nil && regOpts.Token != "" {
		return regOpts.Token
	}
	if tok := strings.TrimSpace(os.Getenv("HF_TOKEN")); tok != "" {
		return tok
	}
	return strings.TrimSpace(os.Getenv("HUGGING_FACE_HUB_TOKEN"))
}

func hfBaseURL(n model.Name, regOpts *registryOptions) *url.URL {
	base := n.BaseURL()
	if base.Scheme != "http" && regOpts != nil && regOpts.Insecure {
		base.Scheme = "http"
	}
	return base
}

func hfEscapedPathURL(base *url.URL, segments ...string) *url.URL {
	u := *base
	rawSegs := make([]string, 0, len(segments))
	escSegs := make([]string, 0, len(segments))
	for _, seg := range segments {
		rawSegs = append(rawSegs, seg)
		escSegs = append(escSegs, url.PathEscape(seg))
	}
	prefix := strings.TrimRight(base.Path, "/")
	u.Path = prefix + "/" + strings.Join(rawSegs, "/")
	u.RawPath = prefix + "/" + strings.Join(escSegs, "/")
	if u.RawPath == u.Path {
		u.RawPath = ""
	}
	return &u
}

func newHFHTTPClient(baseURL *url.URL, regOpts *registryOptions, token string) *http.Client {
	insecure := regOpts != nil && regOpts.Insecure
	c := &http.Client{
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 10 {
				return errMaxRedirectsExceeded
			}
			if err := transfer.ValidateRedirectScheme(req.URL, baseURL.String()); err != nil {
				return err
			}
			if !insecure && !strings.EqualFold(req.URL.Host, via[0].URL.Host) {
				if !isAllowedHost(via[0].URL.Hostname()) || !isAllowedHost(req.URL.Hostname()) {
					return errBlockedRedirect
				}
			}
			if isHuggingFaceHost(req.URL.Hostname()) && token != "" {
				req.Header.Set("Authorization", "Bearer "+token)
			} else {
				req.Header.Del("Authorization")
			}
			return nil
		},
	}
	if testMakeRequestDialContext != nil {
		tr := http.DefaultTransport.(*http.Transport).Clone()
		tr.DialContext = testMakeRequestDialContext
		c.Transport = tr
	}
	return c
}

func newHFRequest(ctx context.Context, requestURL *url.URL, token string) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, requestURL.String(), nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", fmt.Sprintf("ollama/%s (%s %s) Go/%s", version.Version, runtime.GOARCH, runtime.GOOS, runtime.Version()))
	if token != "" && isHuggingFaceHost(requestURL.Hostname()) {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	return req, nil
}

func pullHuggingFaceSafetensorsModel(
	ctx context.Context,
	n model.Name,
	runner string,
	regOpts *registryOptions,
	deleteMap map[string]struct{},
	fn func(api.ProgressResponse),
) error {
	if runner != "" && !strings.EqualFold(runner, manifest.RunnerMLX) {
		return fmt.Errorf("%w for runners: %s", manifest.ErrNoCompatibleManifest, runner)
	}

	revision := huggingFaceRevision(n.Tag)
	baseURL := hfBaseURL(n, regOpts)
	token := huggingFaceToken(regOpts)
	client := newHFHTTPClient(baseURL, regOpts, token)
	if tr, ok := client.Transport.(*http.Transport); ok {
		defer tr.CloseIdleConnections()
	}

	tree, err := fetchHFTree(ctx, client, baseURL, n, revision, token, regOpts != nil && regOpts.Insecure)
	if err != nil {
		return err
	}

	if err := validateHFSafetensorsRepo(n, revision, tree); err != nil {
		return err
	}

	if err := checkMLXRuntime(); err != nil {
		slog.Debug("MLX runtime is unavailable for Hugging Face safetensors pull", "model", n.DisplayShortest(), "error", err)
		return fmt.Errorf("this model requires MLX support, but %w", err)
	}

	var configData []byte
	var arch string
	if _, hasConfig := tree["config.json"]; hasConfig {
		configURL := hfEscapedPathURL(baseURL, n.Namespace, n.Model, "resolve", revision, "config.json")
		configData, err = fetchHFSmallFile(ctx, client, configURL, token, "config.json", maxSafetensorsMetadataSize)
		if err != nil {
			return fmt.Errorf("fetch config.json: %w", err)
		}
		arch, err = validateHFConfigForMLX(configData)
		if err != nil {
			return err
		}
	} else {
		arch = "LayaForDecision"
		if !mlxrunner.SupportsArchitecture(arch) {
			return fmt.Errorf("%w: model %q", create.ErrUnsupportedMLXArchitecture, arch)
		}
	}

	var indexData []byte
	if _, hasIndex := tree["model.safetensors.index.json"]; hasIndex {
		indexURL := hfEscapedPathURL(baseURL, n.Namespace, n.Model, "resolve", revision, "model.safetensors.index.json")
		indexData, err = fetchHFSmallFile(ctx, client, indexURL, token, "model.safetensors.index.json", maxSafetensorsMetadataSize)
		if err != nil {
			return fmt.Errorf("fetch model.safetensors.index.json: %w", err)
		}
	}

	files, err := planHuggingFaceFiles(tree, arch, indexData)
	if err != nil {
		return err
	}

	stageDir, err := mkTempHFStagingDir()
	if err != nil {
		return fmt.Errorf("create staging directory: %w", err)
	}
	defer func() {
		if rmErr := os.RemoveAll(stageDir); rmErr != nil {
			slog.Warn("failed to remove Hugging Face staging directory", "dir", stageDir, "error", rmErr)
		}
	}()

	if configData != nil {
		if err := writeStagedFile(stageDir, "config.json", configData); err != nil {
			return err
		}
	}
	if indexData != nil {
		if err := writeStagedFile(stageDir, "model.safetensors.index.json", indexData); err != nil {
			return err
		}
	}

	var downloadList []string
	var totalBytes int64
	for _, relPath := range files {
		if relPath == "config.json" && configData != nil {
			continue
		}
		if relPath == "model.safetensors.index.json" && indexData != nil {
			continue
		}
		downloadList = append(downloadList, relPath)
		if entry, ok := tree[relPath]; ok {
			if sz := entry.effectiveSize(); sz > 0 {
				totalBytes += sz
			}
		}
	}

	tracker := newHFProgressTracker(totalBytes, fn)
	tracker.emit(true)

	for _, relPath := range downloadList {
		if err := ctx.Err(); err != nil {
			return err
		}
		entry := tree[relPath]
		fileURL := hfEscapedPathURL(baseURL, append([]string{n.Namespace, n.Model, "resolve", revision}, strings.Split(relPath, "/")...)...)
		if err := downloadHFFile(ctx, client, fileURL, token, stageDir, relPath, entry, tracker); err != nil {
			return err
		}
	}
	tracker.emit(true)

	progressFn := func(status string) {
		fn(api.ProgressResponse{Status: status})
	}

	manifestWriter := create.NewSafetensorsManifestWriter(create.SafetensorsManifestOptions{
		MinVersion:          create.SafetensorsMinOllamaVersion,
		BeforeWriteManifest: func() { fn(api.ProgressResponse{Status: "writing manifest"}) },
	})
	writeManifest := func(ctx context.Context, modelName string, info create.ManifestInfo) error {
		if len(info.ModelConfig.Capabilities) == 0 {
			info.ModelConfig.Capabilities = []string{"completion"}
		}
		return manifestWriter(ctx, modelName, info)
	}

	if err := create.Create(ctx, n.String(), stageDir, create.PipelineOptions{
		Validation: hfCreateValidationOptions(),
	}, create.ManifestBlobStore{}, writeManifest, progressFn); err != nil {
		return err
	}

	if !envconfig.NoPrune() && len(deleteMap) > 0 {
		fn(api.ProgressResponse{Status: "removing unused layers"})
		if _, err := manifest.RemoveUnreferencedBlobs(candidateBlobDigests(deleteMap)...); err != nil {
			fn(api.ProgressResponse{Status: fmt.Sprintf("couldn't remove unused layers: %v", err)})
		}
	}

	fn(api.ProgressResponse{Status: "success"})
	return nil
}

func fetchHFTree(ctx context.Context, client *http.Client, baseURL *url.URL, n model.Name, revision, token string, insecure bool) (map[string]hfTreeEntry, error) {
	treeURL := hfEscapedPathURL(baseURL, "api", "models", n.Namespace, n.Model, "tree", revision)
	q := treeURL.Query()
	q.Set("recursive", "true")
	treeURL.RawQuery = q.Encode()

	files := make(map[string]hfTreeEntry)
	currentURL := treeURL

	for range maxHFTreePages {
		req, err := newHFRequest(ctx, currentURL, token)
		if err != nil {
			return nil, err
		}
		req.Header.Set("Accept", "application/json")

		resp, err := client.Do(req)
		if err != nil {
			return nil, fmt.Errorf("fetch Hugging Face repository tree: %w", err)
		}

		entries, nextLink, statusCode, bodyText, readErr := readHFTreeResponse(resp)
		if readErr != nil {
			return nil, readErr
		}
		if statusCode != http.StatusOK {
			return nil, hfAPIStatusError(n, revision, statusCode, bodyText, token != "")
		}

		for _, entry := range entries {
			if entry.Type != "file" || entry.Path == "" {
				continue
			}
			if err := validateCreateFilePath(entry.Path); err != nil {
				continue
			}
			files[entry.Path] = entry
		}

		if nextLink == "" {
			return files, nil
		}
		nextURL, err := resolveHFNextURL(currentURL, baseURL, nextLink, insecure)
		if err != nil {
			return nil, err
		}
		currentURL = nextURL
	}

	return nil, fmt.Errorf("Hugging Face repository tree exceeded %d pages", maxHFTreePages)
}

func readHFTreeResponse(resp *http.Response) ([]hfTreeEntry, string, int, string, error) {
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, err := io.ReadAll(io.LimitReader(resp.Body, 16*1024))
		if err != nil {
			return nil, "", resp.StatusCode, "", fmt.Errorf("read Hugging Face API error response: %w", err)
		}
		return nil, "", resp.StatusCode, string(body), nil
	}

	var entries []hfTreeEntry
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxSafetensorsMetadataSize)).Decode(&entries); err != nil {
		return nil, "", resp.StatusCode, "", fmt.Errorf("decode Hugging Face repository tree: %w", err)
	}
	return entries, parseNextLink(resp.Header.Values("Link")), resp.StatusCode, "", nil
}

func hfAPIStatusError(n model.Name, revision string, statusCode int, body string, hasToken bool) error {
	switch statusCode {
	case http.StatusUnauthorized, http.StatusForbidden:
		if !hasToken {
			return fmt.Errorf("Hugging Face repository %s requires authentication (%d); set HF_TOKEN and retry", n.DisplayNamespaceModel(), statusCode)
		}
		return fmt.Errorf("access denied for Hugging Face repository %s (%d): %s", n.DisplayNamespaceModel(), statusCode, strings.TrimSpace(body))
	case http.StatusNotFound:
		return fmt.Errorf("Hugging Face repository %s (revision %q) not found", n.DisplayNamespaceModel(), revision)
	default:
		return fmt.Errorf("Hugging Face API returned %d: %s", statusCode, strings.TrimSpace(body))
	}
}

func parseNextLink(links []string) string {
	for _, header := range links {
		for _, part := range strings.Split(header, ",") {
			segs := strings.Split(strings.TrimSpace(part), ";")
			if len(segs) < 2 {
				continue
			}
			rawURL := strings.TrimSpace(segs[0])
			if !strings.HasPrefix(rawURL, "<") || !strings.HasSuffix(rawURL, ">") {
				continue
			}
			for _, attr := range segs[1:] {
				attr = strings.TrimSpace(attr)
				if attr == `rel="next"` || attr == "rel=next" {
					return strings.TrimSuffix(strings.TrimPrefix(rawURL, "<"), ">")
				}
			}
		}
	}
	return ""
}

func resolveHFNextURL(currentURL, baseURL *url.URL, nextLink string, insecure bool) (*url.URL, error) {
	parsed, err := url.Parse(nextLink)
	if err != nil {
		return nil, fmt.Errorf("invalid Hugging Face pagination link: %w", err)
	}
	nextURL := currentURL.ResolveReference(parsed)
	if err := transfer.ValidateRedirectScheme(nextURL, baseURL.String()); err != nil {
		return nil, err
	}
	if !insecure && !strings.EqualFold(nextURL.Host, baseURL.Host) && !isHuggingFaceHost(nextURL.Hostname()) {
		return nil, fmt.Errorf("%w: pagination target %s", errBlockedRedirect, nextURL.Host)
	}
	return nextURL, nil
}

func validateHFSafetensorsRepo(n model.Name, revision string, tree map[string]hfTreeEntry) error {
	_, hasConfig := tree["config.json"]
	_, hasLaya := tree["rl_agent_config.json"]
	if !hasConfig && !hasLaya {
		return fmt.Errorf("repository %s (revision %s) is not GGUF and does not contain config.json or safetensors weights", n.DisplayNamespaceModel(), revision)
	}

	_, hasIndex := tree["model.safetensors.index.json"]
	var hasAnySafetensors, hasRootModelSafetensors bool
	for p := range tree {
		if !strings.HasSuffix(p, ".safetensors") {
			continue
		}
		hasAnySafetensors = true
		if !strings.Contains(p, "/") && strings.HasPrefix(p, "model") {
			hasRootModelSafetensors = true
		}
	}

	if (hasIndex && hasAnySafetensors) || hasRootModelSafetensors {
		return nil
	}
	return fmt.Errorf("repository %s (revision %s) is not GGUF and does not contain valid safetensors weights", n.DisplayNamespaceModel(), revision)
}

func validateHFConfigForMLX(configData []byte) (string, error) {
	var cfg struct {
		Architectures []string `json:"architectures"`
	}
	if err := json.Unmarshal(configData, &cfg); err != nil {
		return "", fmt.Errorf("parse config.json: %w", err)
	}
	var arch string
	if len(cfg.Architectures) > 0 {
		arch = cfg.Architectures[0]
	}
	if arch == "" {
		return "", fmt.Errorf("%w: config.json does not name an architecture", create.ErrUnsupportedMLXArchitecture)
	}
	if !mlxrunner.SupportsArchitecture(arch) {
		return "", fmt.Errorf("%w: model %q", create.ErrUnsupportedMLXArchitecture, arch)
	}
	return arch, nil
}

func planHuggingFaceFiles(tree map[string]hfTreeEntry, arch string, indexData []byte) ([]string, error) {
	selected := make(map[string]struct{})

	if indexData != nil {
		var index struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(indexData, &index); err != nil {
			return nil, fmt.Errorf("parse model.safetensors.index.json: %w", err)
		}
		if len(index.WeightMap) == 0 {
			return nil, errors.New("model.safetensors.index.json has empty weight_map")
		}
		for _, shard := range index.WeightMap {
			if shard == "" || path.Base(shard) != shard || !strings.HasSuffix(shard, ".safetensors") {
				return nil, fmt.Errorf("tensor index contains invalid shard path %q", shard)
			}
			if _, ok := tree[shard]; !ok {
				return nil, fmt.Errorf("source model is incomplete: missing indexed shard %s", shard)
			}
			selected[shard] = struct{}{}
		}
		selected["model.safetensors.index.json"] = struct{}{}
	} else {
		var monolithic bool
		var weightCount int
		for p := range tree {
			if strings.Contains(p, "/") || !strings.HasSuffix(p, ".safetensors") || !strings.HasPrefix(p, "model") {
				continue
			}
			if p == "model.safetensors" {
				monolithic = true
			}
			selected[p] = struct{}{}
			weightCount++
		}
		if monolithic && weightCount > 1 {
			return nil, errors.New("found both model.safetensors and sharded model-*.safetensors weights: ambiguous source")
		}
		if weightCount == 0 {
			return nil, errors.New("no model weights found in repository")
		}
	}

	if _, ok := tree["joint_head.safetensors"]; ok {
		selected["joint_head.safetensors"] = struct{}{}
	}
	if arch == "Qwen3_5Model" {
		if _, ok := tree["readout.safetensors"]; ok {
			selected["readout.safetensors"] = struct{}{}
		}
	}
	if arch == "GradiumPhonon" {
		if _, ok := tree["default-voice.safetensors"]; !ok {
			return nil, errors.New("Phonon checkpoint requires default-voice.safetensors")
		}
		selected["default-voice.safetensors"] = struct{}{}
		for p := range tree {
			if strings.HasPrefix(p, "voices/") && !strings.Contains(strings.TrimPrefix(p, "voices/"), "/") && strings.HasSuffix(p, ".safetensors") {
				selected[p] = struct{}{}
			}
		}
	}
	if arch == "Lfm3OmniForConditionalGeneration" || arch == "Lfm3AudioForConditionalGeneration" {
		for _, required := range []string{"audio_tokenizer/model.safetensors", "audio_tokenizer/config.json"} {
			if _, ok := tree[required]; !ok {
				return nil, fmt.Errorf("LFM3 speech output requires %s", required)
			}
			selected[required] = struct{}{}
		}
	}

	for p := range tree {
		if strings.Contains(p, "/") {
			continue
		}
		if strings.HasSuffix(p, ".json") || p == "chat_template.jinja" {
			selected[p] = struct{}{}
		}
	}

	if _, ok := tree["rl_agent_config.json"]; ok {
		for _, rel := range []string{"encoder/config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"} {
			if _, ok := tree[rel]; ok {
				selected[rel] = struct{}{}
			}
		}
	}

	if arch == "Qwen4MoeForConditionalGeneration" {
		if _, hasRootTok := tree["tokenizer.json"]; !hasRootTok {
			if _, ok := tree["tokenizer-compat/tokenizer.json"]; ok {
				selected["tokenizer-compat/tokenizer.json"] = struct{}{}
			}
		}
	}

	files := make([]string, 0, len(selected))
	for p := range selected {
		files = append(files, p)
	}
	slices.Sort(files)
	return files, nil
}

func fetchHFSmallFile(ctx context.Context, client *http.Client, fileURL *url.URL, token, name string, maxBytes int64) ([]byte, error) {
	req, err := newHFRequest(ctx, fileURL, token)
	if err != nil {
		return nil, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return nil, fmt.Errorf("HTTP %d for %s: %s", resp.StatusCode, name, strings.TrimSpace(string(body)))
	}

	data, err := io.ReadAll(io.LimitReader(resp.Body, maxBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxBytes {
		return nil, fmt.Errorf("metadata file %s exceeds maximum %d bytes", name, maxBytes)
	}
	return data, nil
}

func writeStagedFile(stageDir, relPath string, data []byte) error {
	dst := filepath.Join(stageDir, filepath.FromSlash(relPath))
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	return os.WriteFile(dst, data, 0o644)
}

func downloadHFFile(
	ctx context.Context,
	client *http.Client,
	fileURL *url.URL,
	token string,
	stageDir string,
	relPath string,
	entry hfTreeEntry,
	tracker *hfProgressTracker,
) error {
	req, err := newHFRequest(ctx, fileURL, token)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("download %s: %w", relPath, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("download %s: HTTP %d: %s", relPath, resp.StatusCode, strings.TrimSpace(string(body)))
	}

	if entry.effectiveSize() <= 0 && resp.ContentLength > 0 {
		tracker.addTotal(resp.ContentLength)
	}

	dst := filepath.Join(stageDir, filepath.FromSlash(relPath))
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}

	f, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}

	var src io.Reader = create.ReaderWithContext(ctx, resp.Body)
	isMeta := isSafetensorsMetadataFile(relPath)
	if isMeta {
		src = io.LimitReader(src, maxSafetensorsMetadataSize+1)
	}

	expectedDigest := entry.expectedSHA256()
	h := sha256.New()
	var dstWriter io.Writer = f
	if expectedDigest != "" {
		dstWriter = io.MultiWriter(f, h)
	}

	pw := &hfProgressWriter{tracker: tracker}
	written, copyErr := io.Copy(io.MultiWriter(dstWriter, pw), src)
	closeErr := f.Close()
	if copyErr != nil {
		return fmt.Errorf("download %s: %w", relPath, copyErr)
	}
	if closeErr != nil {
		return fmt.Errorf("close %s: %w", relPath, closeErr)
	}
	if isMeta && written > maxSafetensorsMetadataSize {
		return fmt.Errorf("metadata file %s exceeds maximum %d bytes", relPath, maxSafetensorsMetadataSize)
	}
	if expectedDigest != "" {
		got := hex.EncodeToString(h.Sum(nil))
		if !strings.EqualFold(got, expectedDigest) {
			return fmt.Errorf("%w for %s: want %s, got %s", errDigestMismatch, relPath, expectedDigest, got)
		}
	}
	return nil
}

type hfProgressTracker struct {
	mu        sync.Mutex
	total     int64
	completed int64
	lastEmit  time.Time
	fn        func(api.ProgressResponse)
}

func newHFProgressTracker(total int64, fn func(api.ProgressResponse)) *hfProgressTracker {
	return &hfProgressTracker{
		total: total,
		fn:    fn,
	}
}

func (p *hfProgressTracker) addTotal(n int64) {
	if n <= 0 {
		return
	}
	p.mu.Lock()
	p.total += n
	p.mu.Unlock()
}

func (p *hfProgressTracker) addCompleted(n int64) {
	if n <= 0 {
		return
	}
	p.mu.Lock()
	p.completed += n
	shouldEmit := time.Since(p.lastEmit) >= 60*time.Millisecond
	var total, completed int64
	if shouldEmit {
		p.lastEmit = time.Now()
		total, completed = p.total, p.completed
	}
	p.mu.Unlock()
	if shouldEmit && p.fn != nil && total > 0 {
		p.fn(api.ProgressResponse{
			Status:    "pulling model",
			Digest:    "sha256:model",
			Total:     total,
			Completed: completed,
		})
	}
}

func (p *hfProgressTracker) emit(force bool) {
	p.mu.Lock()
	if !force && time.Since(p.lastEmit) < 60*time.Millisecond {
		p.mu.Unlock()
		return
	}
	p.lastEmit = time.Now()
	total, completed := p.total, p.completed
	p.mu.Unlock()
	if p.fn != nil && total > 0 {
		p.fn(api.ProgressResponse{
			Status:    "pulling model",
			Digest:    "sha256:model",
			Total:     total,
			Completed: completed,
		})
	}
}

type hfProgressWriter struct {
	tracker *hfProgressTracker
}

func (w *hfProgressWriter) Write(p []byte) (int, error) {
	w.tracker.addCompleted(int64(len(p)))
	return len(p), nil
}
