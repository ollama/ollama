//go:build cgo && (darwin || ((linux || windows) && cuda))

package main

/*
#cgo CXXFLAGS: -std=c++17
#cgo darwin CXXFLAGS: -x objective-c++
#cgo darwin LDFLAGS: -framework Foundation -framework Metal
#cgo linux CXXFLAGS: -I/usr/local/cuda/include
#cgo linux LDFLAGS: -L/usr/local/cuda/lib64 -lcuda -lnvrtc -lcublas
#cgo windows LDFLAGS: -lcuda -lnvrtc -lcublas
#include <stdlib.h>
#include "runner.h"
*/
import "C"

import (
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"unsafe"

	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/tokenizer"
	"github.com/ollama/ollama/types/model"
)

const maxSlots = C.InkSlots
const responseBuffer = C.InkCopy

func defaultModel() string {
	for _, name := range []string{"inkling-2-mini:26b-a5b-dflash2-nvfp4", "inkling-2-mini:26b-a5b-nvfp4"} {
		if _, err := manifest.ParseNamedManifest(model.ParseName(name)); err == nil {
			return name
		}
	}
	return "inkling-2-mini"
}

//go:embed runner.h
var header string

//go:embed model.h
var layout string

//go:embed gguf.h
var blocks string

//go:embed kernels.inc
var kernels string

//go:embed dflash.inc
var dflash string

//go:embed prefill.inc
var prefill string

type runner struct {
	ptr      *C.Runner
	tok      *tokenizer.Tokenizer
	queue    chan *request
	name     string
	format   string
	draft    string
	capacity int
	cacheDir string
	cacheGB  int64
	files    map[string]bool
}

func newRunner(name string) *runner {
	return &runner{ptr: C.create(), name: name, queue: make(chan *request, maxSlots)}
}

func (r *runner) close() { C.destroy(r.ptr) }

func check(err *C.char) error {
	if err != nil {
		return errors.New(C.GoString(err))
	}
	return nil
}

func (r *runner) tensor(key, typ, file string, offset, size int64) error {
	if r.cacheDir != "" {
		r.files[file] = true
	}
	name, kind, path := C.CString(key), C.CString(typ), C.CString(file)
	defer C.free(unsafe.Pointer(name))
	defer C.free(unsafe.Pointer(kind))
	defer C.free(unsafe.Pointer(path))
	return check(C.tensor(r.ptr, name, kind, path, C.int64_t(offset), C.int64_t(size)))
}

// A release shard and an Ollama tensor layer both describe byte ranges.
// Only the names and storage dtypes differ. Pass the original offsets to C++.
func (r *runner) readShard(path, prefix, namespace string) error {
	f, err := safetensors.OpenForExtraction(path)
	if err != nil {
		return err
	}
	defer f.Close()
	tensors, err := f.ExtractAll()
	if err != nil {
		return err
	}
	for _, t := range tensors {
		if !strings.HasPrefix(t.Name, prefix) {
			continue
		}
		key := strings.TrimPrefix(t.Name, "model.llm.")
		if strings.HasSuffix(key, ".scales") {
			key = strings.TrimSuffix(key, "s")
		}
		if strings.HasSuffix(key, ".biases") {
			key = strings.TrimSuffix(key, "es")
		}
		if err := r.tensor(namespace+key, t.Dtype, path, t.Offset(), t.Size); err != nil {
			return err
		}
	}
	return nil
}

func (r *runner) layers(m *manifest.Manifest, prefix string) error {
	hasDraft := false
	for _, l := range m.TensorLayers() {
		if !strings.HasPrefix(l.Name, prefix) {
			continue
		}
		path, err := manifest.BlobsPath(l.Digest)
		if err != nil {
			return err
		}
		hasDraft = hasDraft || l.Name == "draft.fc.weight" || l.Name == "draft.fuse_weight"
		if err := r.readShard(path, prefix, ""); err != nil {
			return err
		}
	}
	if prefix == "draft." && !hasDraft {
		return errors.New("missing draft weights")
	}
	return nil
}

// The draft can come from a separate tag or the publisher’s directory.
// It contributes no target weights, tokenizer or chat settings.
func (r *runner) loadDraft(m *manifest.Manifest) error {
	if r.draft == "none" || (m == nil && r.draft == "") {
		return nil
	}
	type block struct {
		Block  int   `json:"block_size"`
		Mask   int   `json:"mask_token_id"`
		Layers []int `json:"target_layer_ids"`
	}
	var cfg struct {
		Architectures []string
		Flash         block `json:"dflash_config"`
		block
		Local  []int   `json:"local_layer_ids"`
		Window int     `json:"sliding_window_size"`
		Rank   int     `json:"markov_rank"`
		Head   string  `json:"markov_head_type"`
		Theta  float64 `json:"rope_theta"`
	}
	dir, err := os.Stat(r.draft)
	raw := err == nil && dir.IsDir()
	if raw {
		b, err := os.ReadFile(filepath.Join(r.draft, "config.json"))
		if err != nil {
			return err
		}
		if err := json.Unmarshal(b, &cfg); err != nil {
			return err
		}
	} else {
		if r.draft != "" {
			var err error
			m, err = manifest.ParseNamedManifestForRunner(model.ParseName(r.draft), manifest.RunnerMLX)
			if err != nil {
				return err
			}
		}
		if _, ok := m.ConfigLayer("draft/config.json"); !ok && r.draft == "" {
			return nil
		}
		if err := m.ReadConfigJSON("draft/config.json", &cfg); err != nil {
			return err
		}
	}
	file := "model.safetensors"
	switch {
	case slices.Equal(cfg.Architectures, []string{"DFlash2DraftModel"}):
		if cfg.Flash.Mask != C.InkMask {
			return errors.New("incompatible Inkling 2 Mini mask token")
		}
		cfg.block = cfg.Flash
	case slices.Equal(cfg.Architectures, []string{"Inkling2ForConditionalGenerationMTP"}):
		if cfg.Rank != 256 || cfg.Head != "rnn_hidden" || cfg.Window != 1024 ||
			cfg.Theta != 1e6 || !slices.Equal(cfg.Local, []int{0, 2}) {
			return errors.New("incompatible Inkling 2 Mini DSpark draft")
		}
		if raw {
			if _, err := os.Stat(filepath.Join(r.draft, "mtp.safetensors")); err == nil {
				file = "mtp.safetensors"
			}
		}
	default:
		if r.draft == "" {
			return nil
		}
		return errors.New("expected an Inkling 2 Mini DFlash2 or DSpark draft")
	}
	if cfg.Block != 8 || !slices.Equal(cfg.Layers, []int{5, 23, 41, 48}) {
		return errors.New("incompatible Inkling 2 Mini draft")
	}
	if raw {
		return r.readShard(filepath.Join(r.draft, file), "", "draft.")
	}
	return r.layers(m, "draft.")
}

func (r *runner) safetensors(m *manifest.Manifest, dir string, shards []string) error {
	read := func(name string) ([]byte, error) {
		if m != nil {
			return m.ReadConfig(name)
		}
		return os.ReadFile(filepath.Join(dir, name))
	}
	var conf tokenizer.TokenizerConfig
	var err error
	conf.ConfigJSON, err = read("config.json")
	if err != nil {
		return err
	}
	var cfg struct{ Architectures []string }
	if err := json.Unmarshal(conf.ConfigJSON, &cfg); err != nil {
		return err
	}
	if len(cfg.Architectures) != 1 || cfg.Architectures[0] != "Inkling2LoopForConditionalGeneration" {
		return errors.New("expected Inkling 2 Mini")
	}
	if m != nil {
		if err := r.layers(m, "model.llm."); err != nil {
			return err
		}
	} else {
		for _, path := range shards {
			if err := r.readShard(path, "model.llm.", ""); err != nil {
				return err
			}
		}
	}
	b, err := read("tokenizer.json")
	if err != nil {
		return err
	}
	conf.GenerationConfigJSON, _ = read("generation_config.json")
	conf.TokenizerConfigJSON, _ = read("tokenizer_config.json")
	r.tok, err = tokenizer.LoadFromBytesWithConfig(b, &conf)
	return err
}

func (r *runner) gguf(path string) error {
	f, err := gguf.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	if f.KeyValue("general.architecture").Value.String() != "inkling2_loop" || f.KeyValue("tokenizer.ggml.pre").Value.String() != "inkling2" {
		return errors.New("expected Inkling 2 Mini GGUF")
	}
	for _, t := range f.TensorInfos() {
		if err := r.tensor(t.Name, strings.ToUpper(t.Type.String()), path, f.TensorDataOffset()+int64(t.Offset), t.NumBytes()); err != nil {
			return err
		}
	}
	if err := f.Err(); err != nil {
		return err
	}
	// Inkling uses o200k splits, then byte-level BPE with 60 special tokens.
	tokens := f.KeyValue("tokenizer.ggml.tokens").Value.Strings()
	if len(tokens) != 200058 {
		return errors.New("unexpected Inkling vocabulary")
	}
	vocab := make(map[string]int, 199998)
	var added []map[string]any
	for i, s := range tokens {
		if i < 199998 {
			vocab[s] = i
		} else {
			added = append(added, map[string]any{"id": i, "content": s, "special": true})
		}
	}
	var merges [][2]string
	for _, pair := range f.KeyValue("tokenizer.ggml.merges").Value.Strings() {
		a, b, ok := strings.Cut(pair, " ")
		if !ok {
			return fmt.Errorf("bad GGUF merge %q", pair)
		}
		merges = append(merges, [2]string{a, b})
	}
	b, err := json.Marshal(map[string]any{
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": merges},
		"added_tokens":  added,
		"decoder":       map[string]string{"type": "ByteLevel"},
		"pre_tokenizer": json.RawMessage(`{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}`),
	})
	if err != nil {
		return err
	}
	conf := &tokenizer.TokenizerConfig{ConfigJSON: []byte(`{"eos_token_id":200006}`)}
	r.tok, err = tokenizer.LoadFromBytesWithConfig(b, conf)
	return err
}

// A directory identifies one target. A GGUF projector or a tokenizer's
// config.json beside the main file does not change the target format.
func modelFiles(dir string) (string, []string, error) {
	items, err := os.ReadDir(dir)
	if err != nil {
		return "", nil, err
	}
	var gg string
	var shards []string
	for _, item := range items {
		if item.IsDir() {
			continue
		}
		name := item.Name()
		switch filepath.Ext(name) {
		case ".safetensors":
			shards = append(shards, filepath.Join(dir, name))
		case ".gguf":
			if strings.HasPrefix(name, "mmproj") {
				continue
			}
			if gg != "" {
				return "", nil, errors.New("multiple GGUF models, select a file")
			}
			gg = filepath.Join(dir, name)
		}
	}
	if gg == "" && len(shards) == 0 || gg != "" && len(shards) != 0 {
		return "", nil, errors.New("expected either Safetensors shards or one GGUF model")
	}
	return gg, shards, nil
}

func (r *runner) load(name string, context, slots int) error {
	r.files = make(map[string]bool)
	var path string
	var shards []string
	var m *manifest.Manifest
	var err error
	if fi, statErr := os.Stat(name); statErr == nil && fi.IsDir() {
		path, shards, err = modelFiles(name)
		if err != nil {
			return err
		}
	} else if strings.HasSuffix(name, ".gguf") {
		path = name
	} else {
		// A combined tag may have both children installed. Prefer the
		// packed Safetensors variant on CUDA as well as on Metal.
		n := model.ParseName(name)
		m, err = manifest.ParseNamedManifestForRunner(n, manifest.RunnerMLX)
		if errors.Is(err, manifest.ErrNoCompatibleManifest) {
			m, err = manifest.ParseNamedManifest(n)
		}
		if err != nil {
			return err
		}
		for _, l := range m.Layers {
			if l.MediaType == manifest.MediaTypeImageModel {
				path, err = manifest.BlobsPath(l.Digest)
				if err != nil {
					return err
				}
				break
			}
		}
	}
	var gg C.int
	r.format = manifest.FormatSafetensors
	if path != "" {
		r.format = manifest.FormatGGUF
		if err := r.gguf(path); err != nil {
			return err
		}
		gg = 1
	} else if err := r.safetensors(m, name, shards); err != nil {
		return err
	}
	if err := r.loadDraft(m); err != nil {
		return err
	}
	if eos := r.tok.EOSTokens(); len(eos) != 1 || eos[0] != C.InkEOS {
		return errors.New("unexpected Inkling end token")
	}
	var defines string
	if gg != 0 {
		defines = "#define INK_GGUF 1\n"
	}
	src := C.CString(defines + header + layout + "\n" + blocks + "\n" + kernels + "\n" + dflash + "\n" + prefill)
	defer C.free(unsafe.Pointer(src))
	if err := check(C.load(r.ptr, src, gg, C.int(context), C.int(slots))); err != nil {
		return err
	}
	r.capacity = int(C.capacity(r.ptr))
	if r.cacheDir != "" && r.cacheGB > 0 {
		// Tags can change in place. Scope disk pages to the model and
		// draft files, their versions and the compiled GPU layout.
		h := sha256.New()
		fmt.Fprint(h, "inkling-kv-1", runtime.GOOS, defines, header, layout, blocks, kernels, dflash, prefill)
		var paths []string
		for file := range r.files {
			paths = append(paths, file)
		}
		slices.Sort(paths)
		for _, file := range paths {
			path, err := filepath.Abs(file)
			if err != nil {
				return err
			}
			info, err := os.Stat(path)
			if err != nil {
				return err
			}
			fmt.Fprintf(h, "%q %d %d\n", path, info.Size(), info.ModTime().UnixNano())
		}
		dir := filepath.Join(r.cacheDir, fmt.Sprintf("%x", h.Sum(nil)))
		if err := os.MkdirAll(dir, 0700); err != nil {
			return err
		}
		key := C.CString(dir)
		defer C.free(unsafe.Pointer(key))
		return check(C.disk_cache(r.ptr, key, C.int64_t(r.cacheGB<<30)))
	}
	return nil
}
