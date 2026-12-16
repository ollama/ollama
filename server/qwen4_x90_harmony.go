//go:build harmonyos

package server

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

const (
	qwen4X90Name     = "qwen4:35b"
	qwen4X90Context  = 262144
	qwen4X90Revision = "926874980b8daeb472a04dbf521236a97e0f2327"
	qwen4X90URL      = "https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/" + qwen4X90Revision + "/UD-Q4_K_M/"
)

type qwen4Shard struct {
	name   string
	size   int64
	digest string
}

// Keep the order from the split GGUF. The first blob supplies metadata and
// tokenizer data. The second is an additional model layer, not a projector.
var qwen4X90Shards = [2]qwen4Shard{
	{"Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", 23664328800, "sha256:d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433"},
	{"Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", 11520258240, "sha256:419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"},
}

func qwen4X90Available() bool {
	return runtime.GOARCH == "arm64" && !isKirinPrepackEnvDisabled("LLAMA_KIRIN_NPU") && llm.HasQwen4X90Runner()
}

func isQwen4X90TextModel(m *Model) bool {
	return m.Config.ModelFamily == "qwen4exp" && qwen4X90Available() && llm.IsQwen4X90(m.ModelPath, m.ModelShardPaths)
}

func isQwen4X90Blob(path string) bool {
	for _, shard := range qwen4X90Shards {
		if filepath.Base(path) == strings.Replace(shard.digest, ":", "-", 1) {
			return true
		}
	}
	return false
}

func qwen4X90Ready(first string) bool {
	if !qwen4X90Available() {
		return false
	}
	second, err := manifest.BlobsPath(qwen4X90Shards[1].digest)
	if err != nil || !llm.IsQwen4X90(first, []string{second}) {
		return false
	}
	for i, path := range []string{first, second} {
		fi, err := os.Lstat(path)
		if err != nil || !fi.Mode().IsRegular() || fi.Size() != qwen4X90Shards[i].size {
			return false
		}
	}
	return true
}

func recommendQwen4X90(recs []api.ModelRecommendation) []api.ModelRecommendation {
	local := api.ModelRecommendation{
		Model:         qwen4X90Name,
		Description:   "Qwen4-35B-A3B · Unsloth UD-Q4_K_M · ModelScope · 35.18 GB (2 GGUF files) · Kirin X90 local text chat",
		ContextLength: qwen4X90Context,
	}
	out := make([]api.ModelRecommendation, 0, len(recs)+1)
	added := false
	for _, r := range recs {
		name := strings.TrimSpace(r.Model)
		if model.ParseName(name).EqualFold(model.ParseName(qwen4X90Name)) {
			continue
		}
		if !added && !isCloudRecommendationName(name) {
			out = append(out, local)
			added = true
		}
		out = append(out, r)
	}
	if !added {
		out = append(out, local)
	}
	return out
}

// Only this exact library tag has a pinned ModelScope alternative. No registry
// credentials, caller-provided endpoints, or insecure options reach this client.
func pullQwen4X90(ctx context.Context, n model.Name, runner string, stale map[string]struct{}, fn func(api.ProgressResponse)) (bool, error) {
	if !n.EqualFold(model.ParseName(qwen4X90Name)) || !qwen4X90Available() {
		return false, nil
	}
	if runner != "" && runner != manifest.RunnerLlamaCPP {
		return true, fmt.Errorf("%w for runner %s", manifest.ErrNoCompatibleManifest, runner)
	}
	return true, newQwen4Download().pull(ctx, n, stale, fn)
}

type qwen4Download struct {
	client    *http.Client
	shards    [2]qwen4Shard
	rangeSize int64
	retryWait time.Duration
}

func newQwen4Download() qwen4Download {
	return qwen4Download{
		client: &http.Client{
			Timeout: 15 * time.Minute, // per range, not per model
			CheckRedirect: func(req *http.Request, via []*http.Request) error {
				host := strings.ToLower(req.URL.Hostname())
				if len(via) >= 6 || req.URL.Scheme != "https" || req.URL.User != nil ||
					(req.URL.Port() != "" && req.URL.Port() != "443") ||
					(host != "modelscope.cn" && !strings.HasSuffix(host, ".modelscope.cn")) {
					return errBlockedRedirect
				}
				// Never forward a credential, cookie or stale signed Referer.
				req.Header = http.Header{
					"Accept-Encoding": {"identity"},
					"Range":           {via[0].Header.Get("Range")},
				}
				return nil
			},
		},
		shards:    qwen4X90Shards,
		rangeSize: 128 << 20,
		retryWait: time.Second,
	}
}

// A pull owns the partial files until both shards have been verified. Other
// requests can cancel while waiting without disturbing that download.
var qwen4Pull = make(chan struct{}, 1)

func (d qwen4Download) pull(ctx context.Context, n model.Name, stale map[string]struct{}, fn func(api.ProgressResponse)) error {
	select {
	case qwen4Pull <- struct{}{}:
		defer func() { <-qwen4Pull }()
	case <-ctx.Done():
		return ctx.Err()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	dir, err := manifest.BlobsPath("")
	if err != nil {
		return err
	}
	// PruneLayers removes unrecognized files in blobs/. Keep partial files in
	// a private subdirectory on the same volume so promotion is a rename.
	stage := filepath.Join(dir, ".qwen4-x90")
	if err := os.Mkdir(stage, 0o700); err != nil && !errors.Is(err, os.ErrExist) {
		return err
	}
	fi, err := os.Lstat(stage)
	if err != nil || !fi.IsDir() {
		return errors.New("invalid Qwen4 staging directory")
	}
	for _, shard := range d.shards {
		fn(api.ProgressResponse{Status: "pulling " + shard.digest[7:19], Digest: shard.digest, Total: shard.size})
	}
	var pending [2]string
	buf := make([]byte, 1<<20)
	for i, shard := range d.shards {
		pending[i], err = d.prepare(ctx, stage, shard, buf, fn)
		if err != nil {
			return fmt.Errorf("ModelScope shard %d/%d: %w", i+1, len(d.shards), err)
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	layers := make([]manifest.Layer, 0, len(d.shards))
	for i, shard := range d.shards {
		if pending[i] != "" {
			path, err := manifest.BlobsPath(shard.digest)
			if err != nil {
				return err
			}
			if err := os.Rename(pending[i], path); err != nil {
				return err
			}
			removeGGUFMetadata(shard.digest)
		}
		layer, err := manifest.NewLayerFromLayer(shard.digest, manifest.MediaTypeImageModel, "")
		if err != nil {
			return err
		}
		if layer.Size != shard.size {
			return errors.New("Qwen4 shard size changed before registration")
		}
		layers = append(layers, layer)
		delete(stale, shard.digest)
	}
	cfg := model.ConfigV2{
		ModelFormat: manifest.FormatGGUF, ModelFamily: "qwen4exp", ModelFamilies: []string{"qwen4exp"},
		ModelType: "35B", FileType: "UD-Q4_K_M", BaseName: "Qwen4-35B-A3B",
		ContextLen: qwen4X90Context, EmbedLen: 2048, Capabilities: []string{"completion"},
	}
	data, err := json.Marshal(cfg)
	if err != nil {
		return err
	}
	// Check the contents even when the config's digest path already exists.
	digest, err := manifest.WriteManifestBlob(data)
	if err != nil {
		return err
	}
	config, err := manifest.NewLayerFromLayer(digest, manifest.MediaTypeImageConfig, "")
	if err != nil {
		return err
	}
	delete(stale, config.Digest)
	fn(api.ProgressResponse{Status: "writing manifest"})
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := manifest.WriteManifestWithMetadata(n, config, layers, manifest.RunnerLlamaCPP, manifest.FormatGGUF); err != nil {
		return err
	}
	if len(stale) != 0 && !envconfig.NoPrune() {
		removed, err := manifest.RemoveUnreferencedBlobs(candidateBlobDigests(stale)...)
		removeGGUFMetadata(removed...)
		removeKirinNPUCacheForBlobs(removed...)
		if err != nil {
			fn(api.ProgressResponse{Status: fmt.Sprintf("couldn't remove unused layers: %v", err)})
		}
	}
	fn(api.ProgressResponse{Status: "success"})
	return nil
}

// Rehash both the local cache and any resumed prefix. A filename or matching
// byte count alone is never enough to publish a model.
func (d qwen4Download) prepare(ctx context.Context, dir string, shard qwen4Shard, buf []byte, fn func(api.ProgressResponse)) (string, error) {
	path, err := manifest.BlobsPath(shard.digest)
	if err != nil {
		return "", err
	}
	partial := filepath.Join(dir, filepath.Base(path)+".partial")
	report := func(status string, done int64) {
		fn(api.ProgressResponse{Status: status, Digest: shard.digest, Total: shard.size, Completed: done})
	}
	sum := sha256.New()
	if fi, err := os.Lstat(path); err == nil && fi.Mode().IsRegular() && fi.Size() == shard.size {
		f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW, 0)
		if err != nil {
			return "", err
		}
		n, err := hashQwen4Prefix(ctx, f, sum, buf, report)
		f.Close()
		if err != nil {
			return "", err
		}
		if n == shard.size && fmt.Sprintf("sha256:%x", sum.Sum(nil)) == shard.digest {
			report("using existing layer "+shard.digest[7:19], n)
			return "", nil
		}
		sum.Reset()
	}
	f, err := os.OpenFile(partial, os.O_CREATE|os.O_RDWR|syscall.O_NOFOLLOW, 0o600)
	if err != nil {
		return "", err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return "", err
	}
	if !fi.Mode().IsRegular() {
		return "", errors.New("invalid Qwen4 partial file")
	}
	if st, ok := fi.Sys().(*syscall.Stat_t); ok && st.Nlink != 1 {
		return "", errors.New("Qwen4 partial file has multiple links")
	}
	if fi.Size() > shard.size {
		if err := f.Truncate(0); err != nil {
			return "", err
		}
	}
	offset, err := hashQwen4Prefix(ctx, f, sum, buf, report)
	if err != nil {
		return "", err
	}
	dst := io.MultiWriter(f, sum)
	status := "pulling " + shard.digest[7:19]
	last := time.Time{}
	for retries := 0; offset < shard.size; {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		end := min(offset+d.rangeSize, shard.size)
		n, retry, err := d.readRange(ctx, shard, offset, end, dst, buf, func(done int64) {
			if time.Since(last) >= 250*time.Millisecond {
				report(status, offset+done)
				last = time.Now()
			}
		})
		offset += n
		if err == nil {
			retries = 0
			continue
		}
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		if !retry || retries >= 3 {
			return "", err
		}
		// Always start again at the pinned resolver. The last redirect may
		// have pointed to an expiring CDN URL.
		report("retrying "+shard.digest[7:19], offset)
		select {
		case <-ctx.Done():
			return "", ctx.Err()
		case <-time.After(d.retryWait << retries):
		}
		retries++
	}
	report("verifying sha256 digest", offset)
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if offset != shard.size || fmt.Sprintf("sha256:%x", sum.Sum(nil)) != shard.digest {
		if err := f.Truncate(0); err != nil {
			return "", fmt.Errorf("%w: %v", errDigestMismatch, err)
		}
		return "", errDigestMismatch
	}
	if err := f.Sync(); err != nil {
		return "", err
	}
	if err := f.Close(); err != nil {
		return "", err
	}
	return partial, nil
}

func hashQwen4Prefix(ctx context.Context, f *os.File, dst io.Writer, buf []byte, report func(string, int64)) (int64, error) {
	var done int64
	last := time.Time{}
	for {
		if err := ctx.Err(); err != nil {
			return done, err
		}
		n, err := f.Read(buf)
		if n > 0 {
			if _, werr := dst.Write(buf[:n]); werr != nil {
				return done, werr
			}
			done += int64(n)
			if time.Since(last) >= 250*time.Millisecond {
				report("verifying sha256 digest", done)
				last = time.Now()
			}
		}
		if err == io.EOF {
			return done, nil
		}
		if err != nil {
			return done, err
		}
	}
}

// readRange returns the number of bytes appended and whether the error is
// transient. Never print the redirected URL, headers or CDN response body.
func (d qwen4Download) readRange(ctx context.Context, shard qwen4Shard, start, end int64, dst io.Writer, buf []byte, progress func(int64)) (int64, bool, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, qwen4X90URL+shard.name, nil)
	if err != nil {
		return 0, false, err
	}
	req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", start, end-1))
	req.Header.Set("Accept-Encoding", "identity")
	resp, err := d.client.Do(req)
	if err != nil {
		if errors.Is(err, errBlockedRedirect) {
			return 0, false, errBlockedRedirect
		}
		return 0, true, errors.New("ModelScope connection failed")
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusPartialContent {
		code := resp.StatusCode
		retry := code == 401 || code == 403 || code == 408 || code == 410 || code == 429 || code >= 500
		return 0, retry, fmt.Errorf("ModelScope range request returned HTTP %d", code)
	}
	expected := fmt.Sprintf("bytes %d-%d/%d", start, end-1, shard.size)
	want := end - start
	encoding := resp.Header.Get("Content-Encoding")
	if resp.Header.Get("Content-Range") != expected || (resp.ContentLength >= 0 && resp.ContentLength != want) ||
		(encoding != "" && !strings.EqualFold(encoding, "identity")) {
		return 0, false, errors.New("unexpected ModelScope byte range")
	}
	var done int64
	for done < want {
		if err := ctx.Err(); err != nil {
			return done, false, err
		}
		n, rerr := resp.Body.Read(buf[:min(int64(len(buf)), want-done)])
		if n > 0 {
			if _, err := dst.Write(buf[:n]); err != nil {
				return done, false, err
			}
			done += int64(n)
			progress(done)
		}
		if rerr != nil && done < want {
			return done, true, io.ErrUnexpectedEOF
		}
	}
	return done, false, nil
}
