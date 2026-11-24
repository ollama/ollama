// Package graph admits experimental serialized numerical programs without MLX.
package graph

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"regexp"
	"slices"
	"strings"
)

const (
	Version             = 2
	LegacyVersion       = 1
	CacheVersion        = 3
	ModelContextVersion = 4
	MTPVersion          = 5
	NativeVersion       = 6
	BlockDraftVersion   = 7
	ArchiveLayout       = "mlxfn-64le-query-replay-v1"
	MaxDescriptorBytes  = 8 << 20
)

type Tensor struct {
	Name  string `json:"name"`
	Shape []int  `json:"shape"`
	DType string `json:"dtype"`
}

type Weight struct {
	Name   string `json:"name"`
	Tensor string `json:"tensor"`
	Shape  []int  `json:"shape"`
	DType  string `json:"dtype"`
}

type State struct {
	Tensor
	HistoryAxis *int   `json:"history_axis,omitempty"`
	Init        string `json:"init,omitempty"`
	Cursor      string `json:"cursor,omitempty"`
}

type File struct {
	File   string `json:"file"`
	SHA256 string `json:"sha256"`
}

type Port struct {
	Role string `json:"role"`
	Name string `json:"name"`
}

type HistorySelector struct {
	State     string `json:"state"`
	MinExtent int    `json:"min_extent"`
	MaxExtent int    `json:"max_extent"`
}

type Profile struct {
	File           string           `json:"file"`
	SHA256         string           `json:"sha256"`
	QueryLength    int              `json:"query_length"`
	MinQueryLength int              `json:"min_query_length,omitempty"`
	MaxQueryLength int              `json:"max_query_length,omitempty"`
	Shapeless      bool             `json:"shapeless,omitempty"`
	Selector       *HistorySelector `json:"selector,omitempty"`
	Program        *Program         `json:"program,omitempty"`
	Inputs         []Port           `json:"inputs"`
	Outputs        []Port           `json:"outputs"`
}

type Preparation struct {
	File    string   `json:"file"`
	SHA256  string   `json:"sha256"`
	Inputs  []Port   `json:"inputs"`
	Outputs []Tensor `json:"outputs"`
}

type Descriptor struct {
	Version             int          `json:"version"`
	ArchiveLayout       string       `json:"archive_layout"`
	NativeLibrarySHA256 string       `json:"native_library_sha256"`
	ContextLength       int          `json:"context_length"` // V4 model maximum, not trace capacity.
	HiddenSize          int          `json:"hidden_size"`
	VocabSize           int          `json:"vocab_size"`
	Weights             []Weight     `json:"weights"`
	Preparation         *Preparation `json:"preparation,omitempty"`
	States              []State      `json:"states"`
	Caches              []Cache      `json:"caches,omitempty"`
	Forward             []Profile    `json:"forward"`
	Verify              []Profile    `json:"verify,omitempty"`
	Draft               *Draft       `json:"draft,omitempty"`
	Head                Profile      `json:"head"`
	Assets              []File       `json:"assets"`
	GraphContainer      *File        `json:"graph_container,omitempty"`
}

// GraphFiles returns the complete unique executable member closure.
func (d Descriptor) GraphFiles() []File {
	functions := d.GraphFunctions()
	files := make([]File, 0, len(functions))
	for _, f := range functions {
		files = append(files, File{File: f.File, SHA256: f.SHA256})
	}
	return files
}

// GraphStorageFiles returns the physical files storing the logical graph closure.
func (d Descriptor) GraphStorageFiles() []File {
	if d.GraphContainer != nil {
		return []File{*d.GraphContainer}
	}
	return d.GraphFiles()
}

// Read rejects malformed declared graphs; callers must not fall back to a model author.
func Read(r io.Reader, nativeLibrarySHA256 string) (Descriptor, error) {
	var d Descriptor
	data, err := io.ReadAll(io.LimitReader(r, MaxDescriptorBytes+1))
	if err != nil {
		return d, err
	}
	if len(data) > MaxDescriptorBytes {
		return d, fmt.Errorf("graph metadata exceeds size limit")
	}
	if err := strictJSON(data, &d); err != nil {
		return d, err
	}
	if err := rejectLegacyBlockJSON(data, d.Version); err != nil {
		return d, err
	}
	if err := rejectLegacyNativeJSON(data, d.Version); err != nil {
		return d, err
	}
	if err := rejectLegacyCacheJSON(data, d.Version); err != nil {
		return d, err
	}
	if err := rejectLegacyMTPJSON(data, d.Version); err != nil {
		return d, err
	}
	return d, d.Validate(nativeLibrarySHA256)
}

func Encode(d Descriptor) ([]byte, error) {
	if err := d.Validate(d.NativeLibrarySHA256); err != nil {
		return nil, err
	}
	data, err := json.Marshal(d)
	if err != nil {
		return nil, err
	}
	data = append(data, '\n')
	if _, err := Read(bytes.NewReader(data), d.NativeLibrarySHA256); err != nil {
		return nil, err
	}
	return data, nil
}

var identifier = regexp.MustCompile(`^[A-Za-z0-9_][A-Za-z0-9_.-]{0,255}$`)

func validName(s string) bool { return identifier.MatchString(s) }
func validDigest(s string) bool {
	b, err := hex.DecodeString(s)
	return err == nil && len(b) == 32 && strings.ToLower(s) == s
}
func validMember(s string) bool { return validName(s) && s != "." && s != ".." }
func tensorSize(shape []int, dtype string) (int64, error) {
	width := map[string]int64{"BF16": 2, "F16": 2, "F32": 4, "I32": 4, "U32": 4, "U8": 1}[dtype]
	if width == 0 {
		return 0, fmt.Errorf("unsupported dtype %q", dtype)
	}
	if len(shape) == 0 || len(shape) > 8 {
		return 0, fmt.Errorf("invalid shape rank")
	}
	size := width
	for _, n := range shape {
		if n < 1 || n > 1<<24 || size > (1<<40)/int64(n) {
			return 0, fmt.Errorf("invalid shape")
		}
		size *= int64(n)
	}
	return size, nil
}

func (d Descriptor) weightSize(shape []int, dtype string) (int64, error) {
	if (d.Version == CacheVersion || d.Version == ModelContextVersion || d.Version == MTPVersion || d.nativePrograms()) && shape != nil && len(shape) == 0 && dtype == "F32" {
		return 4, nil
	}
	return tensorSize(shape, dtype)
}

func (d Descriptor) nativePrograms() bool {
	return d.Version == NativeVersion || d.Version == BlockDraftVersion
}

func (d Descriptor) Validate(nativeLibrarySHA256 string) error {
	if d.Version != Version && d.Version != LegacyVersion && d.Version != CacheVersion && d.Version != ModelContextVersion && d.Version != MTPVersion && !d.nativePrograms() {
		return fmt.Errorf("unsupported graph version %d", d.Version)
	}
	if d.Version != BlockDraftVersion {
		if d.Draft != nil && d.Draft.Block != nil {
			return fmt.Errorf("block fields require version 7")
		}
		for _, p := range d.profiles() {
			if p.Program == nil {
				continue
			}
			for _, s := range p.Program.Steps {
				if s.Attention != nil {
					return fmt.Errorf("archived attention requires version 7")
				}
			}
		}
	}
	if d.nativePrograms() {
		for _, p := range d.profiles() {
			if p.Program == nil {
				return fmt.Errorf("version %d requires numerical programs", d.Version)
			}
		}
	} else {
		for _, p := range d.profiles() {
			if p.Program == nil {
				continue
			}
			for _, s := range p.Program.Steps {
				if s.Range != nil {
					return fmt.Errorf("shape ranges require version 6")
				}
				if s.Recurrent != nil {
					return fmt.Errorf("recurrent recipes require version 6")
				}
				if s.Effect != nil {
					return fmt.Errorf("cache effects require version 6")
				}
			}
		}
	}
	if !d.nativePrograms() {
		for _, f := range d.graphFunctions() {
			if f.Compile != "" {
				return fmt.Errorf("compilation policy requires version 6")
			}
		}
	}
	if d.Version == LegacyVersion && d.Preparation != nil {
		return fmt.Errorf("graph version 1 does not support preparation")
	}
	if d.Version != MTPVersion && !d.nativePrograms() {
		if d.Draft != nil || d.Verify != nil {
			return fmt.Errorf("MTP fields require version 5")
		}
		for _, p := range d.profiles() {
			if p.Program != nil || p.MinQueryLength != 0 || p.MaxQueryLength != 0 {
				return fmt.Errorf("MTP fields require version 5")
			}
		}
	}
	if d.ArchiveLayout != ArchiveLayout {
		return fmt.Errorf("unsupported archive layout %q", d.ArchiveLayout)
	}
	if !validDigest(d.NativeLibrarySHA256) || d.NativeLibrarySHA256 != nativeLibrarySHA256 {
		return fmt.Errorf("native library SHA256 mismatch or invalid digest")
	}
	if d.ContextLength < 1 || d.ContextLength > 1<<20 || d.HiddenSize < 1 || d.HiddenSize > 1<<20 || d.VocabSize < 1 || d.VocabSize > 1<<24 {
		return fmt.Errorf("invalid model dimensions")
	}
	if len(d.Weights) == 0 || len(d.Weights) > 8192 || len(d.States) > 2048 || len(d.Forward) == 0 || len(d.Forward) > 128 || len(d.Verify) > 128 || len(d.Assets) > 32 {
		return fmt.Errorf("graph binding count limit")
	}
	weights := map[string]Weight{}
	physical := map[string]Weight{}
	for _, w := range d.Weights {
		if !validName(w.Name) || !validName(w.Tensor) || weights[w.Name].Name != "" {
			return fmt.Errorf("invalid/duplicate weight name %q", w.Name)
		}
		if _, err := d.weightSize(w.Shape, w.DType); err != nil {
			return fmt.Errorf("weight %s: %w", w.Name, err)
		}
		if w.DType != "BF16" && w.DType != "F32" && w.DType != "U32" && w.DType != "U8" {
			return fmt.Errorf("unsupported weight dtype %s", w.DType)
		}
		if old, ok := physical[w.Tensor]; ok && (d.Version == MTPVersion || d.nativePrograms() || old.DType != w.DType || !slices.Equal(old.Shape, w.Shape)) {
			return fmt.Errorf("conflicting physical weight %s", w.Tensor)
		}
		weights[w.Name], physical[w.Tensor] = w, w
	}
	if p := d.Preparation; p != nil {
		inputs := make([]Port, len(d.Weights))
		for i, w := range d.Weights {
			inputs[i] = Port{Role: "weight", Name: w.Name}
		}
		if d.Version == MTPVersion || d.nativePrograms() {
			allowed := map[Port]bool{}
			for _, port := range inputs {
				allowed[port] = true
			}
			if len(p.Inputs) == 0 || !validPorts(p.Inputs, allowed, nil) {
				return fmt.Errorf("invalid preparation inputs")
			}
		} else if !slices.Equal(p.Inputs, inputs) {
			return fmt.Errorf("invalid preparation inputs: require all weights in descriptor order")
		}
		if len(p.Outputs) == 0 || len(p.Outputs) > 8192 {
			return fmt.Errorf("preparation output count limit")
		}
		seen := map[string]bool{}
		for _, output := range p.Outputs {
			if !validName(output.Name) || seen[output.Name] || weights[output.Name].Name != "" {
				return fmt.Errorf("invalid/duplicate preparation output name %q", output.Name)
			}
			if output.DType != "BF16" && output.DType != "F32" && output.DType != "U32" && output.DType != "U8" {
				return fmt.Errorf("preparation output %s: unsupported dtype %q", output.Name, output.DType)
			}
			if _, err := tensorSize(output.Shape, output.DType); err != nil {
				return fmt.Errorf("preparation output %s: %w", output.Name, err)
			}
			seen[output.Name] = true
		}
	}
	states, err := d.validateStates()
	if err != nil {
		return err
	}
	members := map[string]bool{"graph.json": true}
	file := func(f File) error {
		if !validMember(f.File) || members[f.File] {
			return fmt.Errorf("invalid/duplicate member %q", f.File)
		}
		if !validDigest(f.SHA256) {
			return fmt.Errorf("invalid digest for %s", f.File)
		}
		members[f.File] = true
		return nil
	}
	for _, f := range d.Assets {
		if err := file(f); err != nil {
			return err
		}
	}
	if f := d.GraphContainer; f != nil {
		if err := file(*f); err != nil {
			return fmt.Errorf("graph container: %w", err)
		}
		if !strings.HasSuffix(f.File, ".mlxpack") {
			return fmt.Errorf("invalid graph container suffix")
		}
	}
	for _, name := range []string{"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"} {
		if !members[name] {
			return fmt.Errorf("missing asset %s", name)
		}
	}
	if d.Draft != nil && d.Draft.Block != nil {
		if err := d.Draft.Block.validateGeometry(d.ContextLength); err != nil {
			return err
		}
	}
	if d.Version == MTPVersion || d.nativePrograms() {
		for _, p := range d.profiles() {
			if err := p.validateProgram(d.ContextLength); err != nil {
				return err
			}
		}
	}
	definitions := map[string]Function{}
	for _, f := range d.graphFunctions() {
		if d.nativePrograms() && f.Compile != "raw" && f.Compile != "fixed" && f.Compile != "shapeless" {
			return fmt.Errorf("invalid compilation policy %q for %s", f.Compile, f.File)
		}
		if old, ok := definitions[f.File]; ok && (d.Version == MTPVersion || d.nativePrograms()) {
			if old != f {
				return fmt.Errorf("conflicting graph function %s", f.File)
			}
			continue
		}
		definitions[f.File] = f
		if err := file(File{File: f.File, SHA256: f.SHA256}); err != nil {
			return err
		}
		if !strings.HasSuffix(f.File, ".mlxfn") {
			return fmt.Errorf("invalid graph member suffix")
		}
	}
	if d.Version == MTPVersion || d.nativePrograms() {
		return d.validateMTP(weights, states)
	}
	for _, p := range d.Forward {
		if p.QueryLength < 1 || p.QueryLength > d.ContextLength || !p.Shapeless {
			return fmt.Errorf("invalid forward query length/shapeless contract")
		}
		if p.Selector != nil {
			s := states[p.Selector.State]
			if s.HistoryAxis == nil || p.Selector.MinExtent < p.QueryLength || p.Selector.MaxExtent < p.Selector.MinExtent || p.Selector.MaxExtent > d.ContextLength {
				return fmt.Errorf("invalid history selector")
			}
		}
		inputs := []Port{{Role: "tokens", Name: "tokens"}, {Role: "positions", Name: "positions"}}
		outputs := []Port{{Role: "hidden", Name: "hidden"}}
		for _, w := range d.Weights {
			inputs = append(inputs, Port{Role: "weight", Name: w.Name})
		}
		if d.Preparation != nil {
			for _, output := range d.Preparation.Outputs {
				inputs = append(inputs, Port{Role: "prepared", Name: output.Name})
			}
		}
		for _, s := range d.States {
			inputs = append(inputs, Port{Role: "state", Name: s.Name})
			outputs = append(outputs, Port{Role: "state", Name: s.Name})
			if s.HistoryAxis != nil {
				inputs = append(inputs, Port{Role: "history_write", Name: s.Name}, Port{Role: "history_positions", Name: s.Name})
			}
		}
		if !samePorts(p.Inputs, inputs) || !samePorts(p.Outputs, outputs) {
			return fmt.Errorf("invalid forward ports %s", p.File)
		}
	}
	h := d.Head
	if h.QueryLength != 1 || h.Shapeless || h.Selector != nil || !samePorts(h.Outputs, []Port{{Role: "logits", Name: "logits"}}) {
		return fmt.Errorf("unsupported head contract")
	}
	if d.Version == CacheVersion || d.Version == ModelContextVersion {
		seen := map[Port]bool{}
		for _, p := range h.Inputs {
			if seen[p] || (p != (Port{Role: "hidden", Name: "hidden"}) && (p.Role != "weight" || weights[p.Name].Name == "")) {
				return fmt.Errorf("invalid head ports")
			}
			seen[p] = true
		}
		if !seen[Port{Role: "hidden", Name: "hidden"}] || len(seen) < 2 {
			return fmt.Errorf("invalid head ports: require hidden and source weights")
		}
		return d.validateCoverage()
	}
	if len(h.Inputs) != 2 {
		return fmt.Errorf("unsupported head contract")
	}
	var headWeight Weight
	for _, p := range h.Inputs {
		if p.Role == "weight" {
			headWeight = weights[p.Name]
		}
	}
	if headWeight.DType != "BF16" || !slices.Equal(headWeight.Shape, []int{d.VocabSize, d.HiddenSize}) || !samePorts(h.Inputs, []Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: headWeight.Name}}) {
		return fmt.Errorf("invalid head ports/projection weight")
	}
	return d.validateCoverage()
}

func (d Descriptor) validateCoverage() error {
	if d.Version == CacheVersion || d.Version == ModelContextVersion {
		return d.validateCacheCoverage()
	}
	groups := map[int][][2]int{}
	for _, p := range d.Forward {
		interval := [2]int{p.QueryLength, d.ContextLength}
		if p.Selector != nil {
			interval = [2]int{p.Selector.MinExtent, p.Selector.MaxExtent}
		}
		groups[p.QueryLength] = append(groups[p.QueryLength], interval)
	}
	if len(groups[1]) == 0 {
		return fmt.Errorf("forward coverage requires query length 1")
	}
	for q, ranges := range groups {
		slices.SortFunc(ranges, func(a, b [2]int) int { return a[0] - b[0] })
		next := q
		for _, r := range ranges {
			if r[0] != next {
				return fmt.Errorf("forward coverage gap/overlap for query %d", q)
			}
			next = r[1] + 1
		}
		if next != d.ContextLength+1 {
			return fmt.Errorf("incomplete forward coverage for query %d", q)
		}
	}
	return nil
}

// SelectForward uses the post-update active extent, never backing capacity.
// Call on a validated descriptor; query lengths remain exact.
func (d Descriptor) SelectForward(queryLength, position int) (Profile, error) {
	if d.Version == CacheVersion || d.Version == ModelContextVersion || d.Version == MTPVersion || d.nativePrograms() {
		return Profile{}, fmt.Errorf("version %d requires planned history extents", d.Version)
	}
	if queryLength < 1 || position < 0 || queryLength > d.ContextLength || position > d.ContextLength-queryLength {
		return Profile{}, fmt.Errorf("invalid forward geometry")
	}
	var selected *Profile
	for i := range d.Forward {
		p := &d.Forward[i]
		if p.QueryLength != queryLength {
			continue
		}
		if p.Selector != nil && (position+queryLength < p.Selector.MinExtent || position+queryLength > p.Selector.MaxExtent) {
			continue
		}
		if selected != nil {
			return Profile{}, fmt.Errorf("ambiguous forward profile")
		}
		selected = p
	}
	if selected == nil {
		return Profile{}, fmt.Errorf("no forward profile for query %d at %d", queryLength, position)
	}
	return *selected, nil
}

func samePorts(got, want []Port) bool {
	if len(got) != len(want) {
		return false
	}
	seen := map[Port]bool{}
	for _, p := range got {
		if seen[p] {
			return false
		}
		seen[p] = true
	}
	for _, p := range want {
		if !seen[p] {
			return false
		}
	}
	return true
}

// Reject duplicates and nulls before typed decoding; Go's decoder accepts both.
func strictJSON(data []byte, out any) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	var value func(int) error
	value = func(depth int) error {
		if depth > 32 {
			return fmt.Errorf("JSON nesting limit")
		}
		token, err := dec.Token()
		if err != nil {
			return err
		}
		if token == nil {
			return fmt.Errorf("null JSON value")
		}
		switch token {
		case json.Delim('{'):
			seen := map[string]bool{}
			for dec.More() {
				key, err := dec.Token()
				if err != nil {
					return err
				}
				s, ok := key.(string)
				if !ok || seen[s] {
					return fmt.Errorf("duplicate JSON key %v", key)
				}
				seen[s] = true
				if err := value(depth + 1); err != nil {
					return err
				}
			}
			_, err = dec.Token()
		case json.Delim('['):
			for dec.More() {
				if err := value(depth + 1); err != nil {
					return err
				}
			}
			_, err = dec.Token()
		}
		return err
	}
	if err := value(0); err != nil {
		return err
	}
	if _, err := dec.Token(); err != io.EOF {
		return fmt.Errorf("trailing JSON data")
	}
	dec = json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	return dec.Decode(out)
}
