//go:build harmonyos

package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

type qwen4Transport func(*http.Request) (*http.Response, error)

func (f qwen4Transport) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func qwen4TestStore(t *testing.T) (qwen4Download, model.Name, *[2][]byte, *[]string) {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	d := newQwen4Download()
	d.rangeSize, d.retryWait = 8, 0
	data := [2][]byte{[]byte("first GGUF shard 123456"), []byte("second shard 789")}
	for i, b := range data {
		d.shards[i].digest = fmt.Sprintf("sha256:%x", sha256.Sum256(b))
		d.shards[i].size = int64(len(b))
	}
	var requests []string
	d.client.Transport = qwen4Transport(func(r *http.Request) (*http.Response, error) {
		t.Helper()
		for _, name := range []string{"Authorization", "Cookie", "Proxy-Authorization", "Referer"} {
			if r.Header.Get(name) != "" {
				t.Fatalf("unexpected %s", name)
			}
		}
		if r.Method != http.MethodGet || r.Header.Get("Accept-Encoding") != "identity" {
			t.Fatalf("bad request %s %s", r.Method, r.Header)
		}
		for i, shard := range d.shards {
			if r.URL.String() != qwen4X90URL+shard.name {
				continue
			}
			var start, end int
			if _, err := fmt.Sscanf(r.Header.Get("Range"), "bytes=%d-%d", &start, &end); err != nil || start < 0 || end < start || end >= len(data[i]) {
				t.Fatalf("bad range %q", r.Header.Get("Range"))
			}
			requests = append(requests, fmt.Sprintf("%d:%d-%d", i, start, end))
			part := data[i][start : end+1]
			return &http.Response{
				StatusCode: http.StatusPartialContent,
				Header:     http.Header{"Content-Range": {fmt.Sprintf("bytes %d-%d/%d", start, end, len(data[i]))}},
				Body:       io.NopCloser(bytes.NewReader(part)), ContentLength: int64(len(part)),
			}, nil
		}
		t.Fatalf("unexpected request %v", r.URL)
		return nil, nil
	})
	return d, model.ParseName(qwen4X90Name), &data, &requests
}

func TestQwen4X90Recommendation(t *testing.T) {
	recs := []api.ModelRecommendation{
		{Model: "gpt-oss:cloud"}, {Model: "qwen4:35b", Description: "registry"},
		{Model: "qwen3.5:9b"}, {Model: "QWEN4:35B"}, {Model: "qwen4:7b"},
	}
	got := recommendQwen4X90(recs)
	if !slices.Equal(modelRecommendationNames(got), []string{"gpt-oss:cloud", "qwen4:35b", "qwen3.5:9b", "qwen4:7b"}) {
		t.Fatal(modelRecommendationNames(got))
	}
	if !strings.Contains(got[1].Description, "Unsloth") || !strings.Contains(got[1].Description, "35.18 GB") ||
		!strings.Contains(got[1].Description, "ModelScope") || got[1].ContextLength != 262144 ||
		recs[1].Description != "registry" || recommendQwen4X90(nil)[0].Model != qwen4X90Name {
		t.Fatal(got)
	}
	for _, name := range []string{"qwen4", "qwen4:7b", "thirdparty/qwen4:35b", "example.net/library/qwen4:35b"} {
		if handled, err := pullQwen4X90(t.Context(), model.ParseName(name), "", nil, nil); handled || err != nil {
			t.Fatalf("intercepted unrelated registry pull %s", name)
		}
	}
	if !qwen4X90Available() {
		if handled, err := pullQwen4X90(t.Context(), model.ParseName(qwen4X90Name), "", nil, nil); handled || err != nil {
			t.Fatal("intercepted without an installed runner")
		}
	}
}

func TestQwen4X90ResumeInstallReuseDelete(t *testing.T) {
	d, name, data, requests := qwen4TestStore(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	err := d.pull(ctx, name, nil, func(p api.ProgressResponse) {
		if p.Digest == d.shards[1].digest && p.Completed == 8 {
			cancel()
		}
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("pause: %v", err)
	}
	if _, err := manifest.ParseNamedManifest(name); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("registered before both hashes passed: %v", err)
	}
	if err := PruneLayers(); err != nil {
		t.Fatal(err)
	}
	*requests = nil
	var progress []api.ProgressResponse
	if err := d.pull(t.Context(), name, nil, func(p api.ProgressResponse) { progress = append(progress, p) }); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(*requests, []string{"1:8-15"}) || progress[len(progress)-1].Status != "success" {
		t.Fatalf("retry fetched %v, progress %v", *requests, progress)
	}
	mf, err := manifest.ParseNamedManifestForRunner(name, manifest.RunnerLlamaCPP)
	if err != nil || len(mf.Layers) != 2 || mf.Format != manifest.FormatGGUF || mf.Runner != manifest.RunnerLlamaCPP {
		t.Fatalf("registered manifest: %v %v", mf, err)
	}
	configPath, err := manifest.BlobsPath(mf.Config.Digest)
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := os.ReadFile(configPath)
	var meta model.ConfigV2
	if err != nil || json.Unmarshal(cfg, &meta) != nil || meta.ModelFamily != "qwen4exp" ||
		meta.ModelFormat != "gguf" || meta.FileType != "UD-Q4_K_M" || meta.RemoteHost != "" || meta.RemoteModel != "" ||
		!slices.Equal(meta.Capabilities, []string{"completion"}) {
		t.Fatalf("wrong config %q %v", cfg, err)
	}
	for i, shard := range d.shards {
		layer := mf.Layers[i]
		if layer.Digest != shard.digest || layer.Size != shard.size || layer.MediaType != manifest.MediaTypeImageModel {
			t.Fatalf("wrong layer order: %+v", layer)
		}
		path, _ := manifest.BlobsPath(layer.Digest)
		got, err := os.ReadFile(path)
		if err != nil || !bytes.Equal(got, data[i]) {
			t.Fatalf("stored bytes changed for part %d: %v", i, err)
		}
	}
	*requests = nil
	sink := func(api.ProgressResponse) {}
	if err := d.pull(t.Context(), name, nil, sink); err != nil || len(*requests) != 0 {
		t.Fatalf("cache hit: %v, GETs %v", err, *requests)
	}
	// Corruption of the second shard at the correct size must not bypass SHA.
	second, _ := manifest.BlobsPath(d.shards[1].digest)
	if err := os.WriteFile(second, make([]byte, len(data[1])), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := d.pull(t.Context(), name, nil, sink); err != nil || !slices.Equal(*requests, []string{"1:0-7", "1:8-15"}) {
		t.Fatalf("cache repair: %v %v", err, *requests)
	}
	alias := model.ParseName("my-qwen:local")
	if _, err := CopyModel(name, alias); err != nil {
		t.Fatal(err)
	}
	if _, err := manifest.RemoveNamed(name); err != nil {
		t.Fatal(err)
	}
	for _, layer := range mf.Layers {
		path, _ := manifest.BlobsPath(layer.Digest)
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("alias lost a shared shard: %v", err)
		}
	}
	if _, err := manifest.RemoveNamed(alias); err != nil {
		t.Fatal(err)
	}
	for _, layer := range append(mf.Layers, mf.Config) {
		path, _ := manifest.BlobsPath(layer.Digest)
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("unused blob left after last reference: %s %v", filepath.Base(path), err)
		}
	}
}

func TestQwen4X90TagsAndDelete(t *testing.T) {
	d, name, data, _ := qwen4TestStore(t)
	d.rangeSize = 1 << 20
	for i := range d.shards {
		path, digest := createBinFile(t, map[string]any{
			"general.architecture": "qwen4exp", "qwen4exp.block_count": uint32(40),
			"qwen4exp.context_length": uint32(qwen4X90Context), "qwen4exp.embedding_length": uint32(2048),
			"tokenizer.chat_template": "{{ messages }}", "split.no": uint32(i), "split.count": uint32(2),
		}, nil)
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		// createBinFile also registers a local copy. Only the fake HTTP source
		// should supply the test model.
		blob, _ := manifest.BlobsPath(digest)
		if err := os.Remove(blob); err != nil {
			t.Fatal(err)
		}
		data[i] = b
		d.shards[i].digest = digest
		d.shards[i].size = int64(len(b))
	}
	if err := d.pull(t.Context(), name, nil, func(p api.ProgressResponse) {
		if p.Status == "writing manifest" {
			if rows, err := listModels(t.Context()); err != nil || len(rows) != 0 {
				t.Fatalf("premature listing: %v %v", rows, err)
			}
		}
	}); err != nil {
		t.Fatal(err)
	}
	rows, err := listModels(t.Context())
	if err != nil || len(rows) != 1 || rows[0].Name != qwen4X90Name ||
		rows[0].Details.Family != "qwen4exp" || rows[0].Details.ContextLength != qwen4X90Context ||
		rows[0].Details.QuantizationLevel != "UD-Q4_K_M" || rows[0].Details.Runner != manifest.RunnerLlamaCPP {
		t.Fatalf("unexpected /api/tags rows: %+v %v", rows, err)
	}
	m, err := GetModel(qwen4X90Name)
	if err != nil || !m.HasChatTemplate || len(m.ModelShardPaths) != 1 {
		t.Fatalf("missing split GGUF or chat template: %v", err)
	}
	for i, path := range m.modelPaths() {
		want, _ := manifest.BlobsPath(d.shards[i].digest)
		if path != want {
			t.Fatalf("shard %d: %s, want %s", i, path, want)
		}
	}
	deleteModelNamed(t, qwen4X90Name)
	if rows, err := listModels(t.Context()); err != nil || len(rows) != 0 {
		t.Fatalf("still listed after /api/delete: %v %v", rows, err)
	}
	for _, path := range m.modelPaths() {
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("deleted blob: %v", err)
		}
	}
}

func TestQwen4X90CancelRepairKeepsSharedBlobs(t *testing.T) {
	d, name, data, requests := qwen4TestStore(t)
	sink := func(api.ProgressResponse) {}
	if err := d.pull(t.Context(), name, nil, sink); err != nil {
		t.Fatal(err)
	}
	alias := model.ParseName("copy:latest")
	if _, err := CopyModel(name, alias); err != nil {
		t.Fatal(err)
	}
	mf, err := manifest.ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}
	first, _ := manifest.BlobsPath(mf.Layers[0].Digest)
	second, _ := manifest.BlobsPath(mf.Layers[1].Digest)
	config, _ := manifest.BlobsPath(mf.Config.Digest)
	stale := map[string]struct{}{mf.Layers[0].Digest: {}, mf.Layers[1].Digest: {}, mf.Config.Digest: {}}
	bad := bytes.Repeat([]byte{0xab}, len(data[1]))
	if err := os.WriteFile(second, bad, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(config, make([]byte, mf.Config.Size), 0o600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	*requests = nil
	err = d.pull(ctx, name, stale, func(p api.ProgressResponse) {
		if p.Digest == d.shards[1].digest && strings.HasPrefix(p.Status, "pulling ") && p.Completed == 8 {
			cancel()
		}
	})
	if !errors.Is(err, context.Canceled) || !slices.Equal(*requests, []string{"1:0-7"}) {
		t.Fatalf("cancelled repair: %v GETs %v", err, *requests)
	}
	for path, want := range map[string][]byte{first: data[0], second: bad} {
		got, err := os.ReadFile(path)
		if err != nil || !bytes.Equal(got, want) {
			t.Fatalf("cancel changed shared blob %s: %v", path, err)
		}
	}
	for _, n := range []model.Name{name, alias} {
		if other, err := manifest.ParseNamedManifest(n); err != nil || other.Digest() != mf.Digest() {
			t.Fatalf("lost manifest %s: %v", n, err)
		}
	}
	if err := d.pull(t.Context(), name, stale, sink); err != nil || !slices.Equal(*requests, []string{"1:0-7", "1:8-15"}) {
		t.Fatalf("resume repair: %v GETs %v", err, *requests)
	}
	for _, layer := range append(mf.Layers, mf.Config) {
		if err := verifyBlob(layer.Digest); err != nil {
			t.Fatal(err)
		}
	}
}

func TestQwen4X90BadDigestNotPublished(t *testing.T) {
	d, name, data, requests := qwen4TestStore(t)
	data[1][0] ^= 1
	if err := d.pull(t.Context(), name, nil, func(api.ProgressResponse) {}); !errors.Is(err, errDigestMismatch) {
		t.Fatalf("changed content: %v", err)
	}
	if _, err := manifest.ParseNamedManifest(name); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("invalid manifest visible: %v", err)
	}
	for _, shard := range d.shards {
		path, _ := manifest.BlobsPath(shard.digest)
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("published unverified pair: %v", err)
		}
	}
	*requests = nil
	data[1][0] ^= 1
	if err := d.pull(t.Context(), name, nil, func(api.ProgressResponse) {}); err != nil || !slices.Equal(*requests, []string{"1:0-7", "1:8-15"}) {
		t.Fatalf("retry after digest failure: %v GETs %v", err, *requests)
	}
}

func TestQwen4X90InterruptedBodyAndExpiredRedirect(t *testing.T) {
	d, name, _, requests := qwen4TestStore(t)
	normal := d.client.Transport
	calls := 0
	d.client.Transport = qwen4Transport(func(r *http.Request) (*http.Response, error) {
		calls++
		if calls == 1 {
			res, err := normal.RoundTrip(r)
			res.Body = io.NopCloser(io.LimitReader(res.Body, 3))
			return res, err
		}
		if calls == 2 {
			if r.Header.Get("Range") != "bytes=3-10" {
				t.Fatal(r.Header)
			}
			return &http.Response{StatusCode: 302, Header: http.Header{"Location": {"https://cdn-lfs-cn-1.modelscope.cn/a?signature=expired"}}, Body: http.NoBody}, nil
		}
		if calls == 3 {
			if r.URL.Hostname() != "cdn-lfs-cn-1.modelscope.cn" || r.Header.Get("Range") != "bytes=3-10" ||
				r.Header.Get("Referer") != "" || r.Header.Get("Authorization") != "" || r.Header.Get("Cookie") != "" {
				t.Fatalf("bad redirected request: %v", r.Header)
			}
			return &http.Response{StatusCode: http.StatusForbidden, Body: http.NoBody}, nil
		}
		return normal.RoundTrip(r)
	})
	if err := d.pull(t.Context(), name, nil, func(api.ProgressResponse) {}); err != nil {
		t.Fatal(err)
	}
	if (*requests)[1] != "0:3-10" {
		t.Fatalf("did not resume at last valid byte: %v", *requests)
	}
}

func TestQwen4X90UntrustedRedirectAndRange(t *testing.T) {
	for _, dst := range []string{"https://evilmodelscope.cn/x", "http://modelscope.cn/a", "https://127.0.0.1/a", "https://user:key@cdn.modelscope.cn/file", "https://modelscope.cn:8080/a"} {
		t.Run(dst, func(t *testing.T) {
			d, name, _, _ := qwen4TestStore(t)
			calls := 0
			d.client.Transport = qwen4Transport(func(r *http.Request) (*http.Response, error) {
				calls++
				return &http.Response{StatusCode: 302, Header: http.Header{"Location": {dst + "?token=redactme"}}, Body: http.NoBody}, nil
			})
			err := d.pull(t.Context(), name, nil, func(api.ProgressResponse) {})
			if !errors.Is(err, errBlockedRedirect) || strings.Contains(err.Error(), "redactme") || calls != 1 {
				t.Fatalf("invalid redirect: %v (%d calls)", err, calls)
			}
		})
	}
	for _, what := range []string{"length", "offset", "ignored"} {
		t.Run(what, func(t *testing.T) {
			d, name, _, requests := qwen4TestStore(t)
			normal := d.client.Transport
			d.client.Transport = qwen4Transport(func(r *http.Request) (*http.Response, error) {
				res, err := normal.RoundTrip(r)
				if len(*requests) == 2 {
					switch what {
					case "length":
						res.ContentLength++
					case "offset":
						res.Header.Set("Content-Range", "bytes 0-7/23")
					case "ignored":
						res.StatusCode = http.StatusOK
					}
				}
				return res, err
			})
			if err := d.pull(t.Context(), name, nil, func(api.ProgressResponse) {}); err == nil {
				t.Fatal("invalid range accepted")
			}
			d.client.Transport = normal
			if err := d.pull(t.Context(), name, nil, func(api.ProgressResponse) {}); err != nil || (*requests)[2] != "0:8-15" {
				t.Fatalf("changed prefix after invalid range: %v, %v", err, *requests)
			}
		})
	}
}
