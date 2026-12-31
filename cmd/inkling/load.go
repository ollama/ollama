//go:build cgo && (darwin || (linux && cuda))

package main

/*
#cgo CXXFLAGS: -std=c++17
#cgo darwin CXXFLAGS: -x objective-c++
#cgo darwin LDFLAGS: -framework Foundation -framework Metal
#cgo linux CXXFLAGS: -I/usr/local/cuda/include
#cgo linux LDFLAGS: -L/usr/local/cuda/lib64 -lcuda -lnvrtc -lcublas
#include <stdlib.h>
#include "runner.h"
*/
import "C"

import (
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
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
	const draft = "inkling-2-mini:26b-a5b-dflash2-nvfp4"
	if _, err := manifest.ParseNamedManifest(model.ParseName(draft)); err == nil {
		return draft
	}
	return "inkling-2-mini:26b-a5b-nvfp4"
}

//go:embed runner.h
var header string

//go:embed model.h
var layout string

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
	capacity int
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
	name, kind, path := C.CString(key), C.CString(typ), C.CString(file)
	defer C.free(unsafe.Pointer(name))
	defer C.free(unsafe.Pointer(kind))
	defer C.free(unsafe.Pointer(path))
	return check(C.tensor(r.ptr, name, kind, path, C.int64_t(offset), C.int64_t(size)))
}

func (r *runner) safetensors(m *manifest.Manifest) error {
	var cfg struct{ Architectures []string }
	if err := m.ReadConfigJSON("config.json", &cfg); err != nil {
		return err
	}
	if len(cfg.Architectures) != 1 || cfg.Architectures[0] != "Inkling2LoopForConditionalGeneration" {
		return errors.New("expected Inkling 2 Mini")
	}
	var draft struct{ Architectures []string }
	hasDraft := m.ReadConfigJSON("draft/config.json", &draft) == nil &&
		len(draft.Architectures) == 1 && draft.Architectures[0] == "DFlash2DraftModel"
	for _, l := range m.TensorLayers() {
		if !strings.HasPrefix(l.Name, "model.llm.") && !(hasDraft && strings.HasPrefix(l.Name, "draft.")) {
			continue
		}
		path, err := manifest.BlobsPath(l.Digest)
		if err != nil {
			return err
		}
		f, err := safetensors.OpenForExtraction(path)
		if err != nil {
			return err
		}
		all, err := f.ExtractAll()
		f.Close()
		if err != nil {
			return err
		}
		for _, t := range all {
			if err := r.tensor(strings.TrimPrefix(t.Name, "model.llm."), t.Dtype, path, t.Offset(), t.Size); err != nil {
				return err
			}
		}
	}
	b, err := m.ReadConfig("tokenizer.json")
	if err != nil {
		return err
	}
	var conf tokenizer.TokenizerConfig
	conf.ConfigJSON, err = m.ReadConfig("config.json")
	if err != nil {
		return err
	}
	conf.GenerationConfigJSON, _ = m.ReadConfig("generation_config.json")
	conf.TokenizerConfigJSON, _ = m.ReadConfig("tokenizer_config.json")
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

func (r *runner) load(name string, context, slots int) error {
	var path string
	if strings.HasSuffix(name, ".gguf") {
		path = name
	} else {
		m, err := manifest.ParseNamedManifest(model.ParseName(name))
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
		if path == "" {
			if err := r.safetensors(m); err != nil {
				return err
			}
		}
	}
	var gg C.int
	if path != "" {
		if err := r.gguf(path); err != nil {
			return err
		}
		gg = 1
	}
	if eos := r.tok.EOSTokens(); len(eos) != 1 || eos[0] != C.InkEOS {
		return errors.New("unexpected Inkling end token")
	}
	src := C.CString(header + layout + "\n" + kernels + "\n" + dflash + "\n" + prefill)
	defer C.free(unsafe.Pointer(src))
	if err := check(C.load(r.ptr, src, gg, C.int(context), C.int(slots))); err != nil {
		return err
	}
	r.capacity = int(C.capacity(r.ptr))
	return nil
}
