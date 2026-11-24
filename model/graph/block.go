package graph

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

// BlockSpec declares a DFlash2 component and its deterministic selector stages.
// Config is digest-bound here; the producer must compare its parsed dimensions,
// taps, mask, top-k and head ownership against these fields and physical operands.
type BlockSpec struct {
	Config       string         `json:"config"`
	TargetLayers int            `json:"target_layers"`
	Taps         []int          `json:"taps"`
	FeatureSize  int            `json:"feature_size"`
	BlockSize    int            `json:"block_size"`
	MaskToken    int32          `json:"mask_token"`
	TopK         int            `json:"top_k"`
	HeadSource   string         `json:"head_source"`
	Head         Profile        `json:"head"`
	Forward      []BlockProfile `json:"forward"`
	BeforeChoose []Profile      `json:"before_choose"` // candidates [1,L,K], choose_ids and scores [L*K,K], in order.
	AfterChoose  []Profile      `json:"after_choose"`  // tokens, probabilities; the caller retains candidates.
}

// Span is either absent (all zero) or a positive inclusive range and trace.
type Span struct {
	Trace int `json:"trace"`
	Min   int `json:"min"`
	Max   int `json:"max"`
}

// BlockProfile separates pending context rows C from exact proposal rows Q.
// The native owner writes C+Q rows once; Q=0 is context-only.
type BlockProfile struct {
	Context     Span     `json:"context"`
	QueryLength int      `json:"query_length"`
	Inputs      []Port   `json:"inputs"`
	Outputs     []Port   `json:"outputs"`
	Program     *Program `json:"program"`
}

func (p BlockProfile) profile() Profile {
	profile := Profile{QueryLength: p.QueryLength, Inputs: p.Inputs, Outputs: p.Outputs, Program: p.Program}
	if p.QueryLength == 0 {
		profile.QueryLength = p.Context.Trace
		profile.MinQueryLength, profile.MaxQueryLength = p.Context.Min, p.Context.Max
	}
	return profile
}

// Accepts matches an absent or positive context span and an exact query width.
func (p BlockProfile) Accepts(context, query int) bool {
	return context >= 0 && query >= 0 && (context > 0 || query > 0) && query == p.QueryLength && context >= p.Context.Min && context <= p.Context.Max
}

// SelectBlock uses request-local C and Q; no backing arrays or native owners.
// Validate the descriptor first; the caller also checks offset+C+Q capacity.
func (d Descriptor) SelectBlock(context, query int) (BlockProfile, error) {
	if d.Version != BlockDraftVersion || d.Draft == nil || d.Draft.Block == nil {
		return BlockProfile{}, fmt.Errorf("block selection requires version 7 and a block draft")
	}
	if context < 0 || query < 0 || query > d.Draft.Block.BlockSize || context > d.ContextLength-query || context == 0 && query == 0 {
		return BlockProfile{}, fmt.Errorf("invalid block geometry")
	}
	var selected *BlockProfile
	for i := range d.Draft.Block.Forward {
		p := &d.Draft.Block.Forward[i]
		if !p.Accepts(context, query) {
			continue
		}
		if selected != nil {
			return BlockProfile{}, fmt.Errorf("ambiguous block profile")
		}
		selected = p
	}
	if selected == nil {
		return BlockProfile{}, fmt.Errorf("no block profile for C=%d Q=%d", context, query)
	}
	return *selected, nil
}

func (d Descriptor) validateBlock(weights map[string]Weight) error {
	if d.Version != BlockDraftVersion {
		return fmt.Errorf("block draft requires version 7")
	}
	if d.Draft.Method != "dflash2" || d.Draft.Conditioning != "aux_hidden" || len(d.Draft.Forward) != 0 {
		return fmt.Errorf("invalid block draft method/conditioning/forward")
	}
	if len(d.Verify) == 0 {
		return fmt.Errorf("block draft requires target verification")
	}
	b := d.Draft.Block
	if !validMember(b.Config) || b.Config == "config.json" || !slices.ContainsFunc(d.Assets, func(f File) bool { return f.File == b.Config }) {
		return fmt.Errorf("block config must be a distinct admitted asset")
	}
	if b.TargetLayers < 1 || b.TargetLayers > 2048 {
		return fmt.Errorf("invalid block target layers")
	}
	if len(b.Taps) == 0 || len(b.Taps) > b.TargetLayers {
		return fmt.Errorf("invalid block taps")
	}
	for i, tap := range b.Taps {
		if tap < 0 || tap >= b.TargetLayers || i > 0 && tap <= b.Taps[i-1] {
			return fmt.Errorf("invalid block taps: require ordered unique target layer IDs")
		}
	}
	if int64(b.FeatureSize) != int64(len(b.Taps))*int64(d.HiddenSize) || b.FeatureSize > 1<<24 {
		return fmt.Errorf("invalid block feature size")
	}
	if b.MaskToken < 0 || int64(b.MaskToken) >= int64(d.VocabSize) {
		return fmt.Errorf("invalid block mask token")
	}
	if b.TopK < 1 || b.TopK > d.VocabSize {
		return fmt.Errorf("invalid block top-k")
	}
	if b.HeadSource != "own" && b.HeadSource != "target_raw" {
		return fmt.Errorf("invalid block head source")
	}
	if lo, hi := d.Head.queryBounds(); lo != 1 || hi != d.ContextLength {
		return fmt.Errorf("incomplete target head coverage")
	}
	if lo, hi := b.Head.queryBounds(); b.Head.QueryLength != 1 || lo != 1 || hi != b.BlockSize || b.Head.Selector != nil {
		return fmt.Errorf("incomplete block head coverage")
	}
	if err := d.validateBlockPure(b.Head, "block head", weights, []Port{{Role: "hidden", Name: "hidden"}}, []Port{{Role: "logits", Name: "logits"}}); err != nil {
		return err
	}
	if len(b.Head.Inputs) < 2 {
		return fmt.Errorf("invalid block head ports: require projection operands")
	}
	owner := d
	owner.States, owner.Caches = d.Draft.States, d.Draft.Caches
	if _, err := owner.validateStates(); err != nil {
		return fmt.Errorf("block draft: %w", err)
	}
	owners := map[string]string{}
	for _, c := range owner.Caches {
		owners[c.Name] = c.Kind
	}
	for _, p := range b.Forward {
		required := []Port{{Role: "offset", Name: "offset"}}
		if p.Context != (Span{}) {
			required = append(required, Port{Role: "features", Name: "features"})
		}
		var outputs []Port
		if p.QueryLength > 0 {
			required = append(required, Port{Role: "tokens", Name: "tokens"}, Port{Role: "block_offset", Name: "block_offset"})
			outputs = []Port{{Role: "hidden", Name: "hidden"}}
		}
		allowed := d.blockInputs(weights, required)
		if p.QueryLength > 0 {
			allowed[Port{Role: "shape", Name: "tokens"}] = true
		}
		if p.Context != (Span{}) {
			allowed[Port{Role: "shape", Name: "features"}] = true
		}
		if !validPorts(p.Inputs, allowed, required) || !samePorts(p.Outputs, outputs) {
			return fmt.Errorf("invalid block forward ports")
		}
		if err := p.profile().validateEffects(owner.Caches, owners, d.ContextLength); err != nil {
			return fmt.Errorf("block forward: %w", err)
		}
		if err := p.profile().validateAttentionCases(owner.Caches, d.ContextLength, p.Context.Min+p.QueryLength, p.Context.Max+p.QueryLength, p.QueryLength, p.QueryLength); err != nil {
			return fmt.Errorf("block forward: %w", err)
		}
	}
	for _, group := range []struct {
		name            string
		profiles        []Profile
		inputs, outputs []Port
	}{
		{"before_choose", b.BeforeChoose, []Port{{Role: "hidden", Name: "hidden"}, {Role: "logits", Name: "logits"}, {Role: "anchor", Name: "anchor"}}, []Port{{Role: "candidates", Name: "candidates"}, {Role: "choose_ids", Name: "choose_ids"}, {Role: "scores", Name: "scores"}}},
		{"after_choose", b.AfterChoose, []Port{{Role: "candidates", Name: "candidates"}, {Role: "chosen", Name: "chosen"}, {Role: "probabilities", Name: "probabilities"}}, []Port{{Role: "tokens", Name: "tokens"}, {Role: "probabilities", Name: "probabilities"}}},
	} {
		seen := map[int]bool{}
		for _, p := range group.profiles {
			if p.MinQueryLength != 0 || p.MaxQueryLength != 0 || p.Selector != nil {
				return fmt.Errorf("%s requires exact selector widths", group.name)
			}
			if p.QueryLength < 1 || p.QueryLength >= b.BlockSize || seen[p.QueryLength] {
				return fmt.Errorf("invalid %s coverage", group.name)
			}
			seen[p.QueryLength] = true
			if err := d.validateBlockPure(p, group.name, weights, group.inputs, group.outputs); err != nil {
				return err
			}
		}
		if len(seen) != b.BlockSize-1 {
			return fmt.Errorf("incomplete %s coverage", group.name)
		}
	}
	return nil
}

func (d Descriptor) blockInputs(weights map[string]Weight, required []Port) map[Port]bool {
	allowed := map[Port]bool{}
	for _, p := range required {
		allowed[p] = true
	}
	for name := range weights {
		allowed[Port{Role: "weight", Name: name}] = true
	}
	if d.Preparation != nil {
		for _, p := range d.Preparation.Outputs {
			allowed[Port{Role: "prepared", Name: p.Name}] = true
		}
	}
	return allowed
}

func (d Descriptor) validateBlockPure(p Profile, role string, weights map[string]Weight, inputs, outputs []Port) error {
	if !validPorts(p.Inputs, d.blockInputs(weights, inputs), inputs) || !slices.Equal(p.Outputs, outputs) {
		return fmt.Errorf("invalid %s ports", role)
	}
	for _, s := range p.Program.Steps {
		if s.Effect != nil || s.Recurrent != nil || s.Attention != nil {
			return fmt.Errorf("%s forbids cache effects", role)
		}
	}
	return nil
}

func (b BlockSpec) validateGeometry(context int) error {
	if b.BlockSize < 2 || b.BlockSize > 128 || b.BlockSize > context {
		return fmt.Errorf("invalid block size")
	}
	if len(b.Forward) == 0 || len(b.Forward) > 512 || len(b.BeforeChoose) > 128 || len(b.AfterChoose) > 128 {
		return fmt.Errorf("block binding count limit")
	}
	groups := map[int][]Span{}
	for _, p := range b.Forward {
		if p.QueryLength < 0 || p.QueryLength > b.BlockSize {
			return fmt.Errorf("invalid block query length")
		}
		c := p.Context
		if c != (Span{}) && (c.Min < 1 || c.Min > c.Trace || c.Trace > c.Max || c.Max > context-p.QueryLength) {
			return fmt.Errorf("invalid block context span")
		}
		if c == (Span{}) && p.QueryLength == 0 {
			return fmt.Errorf("empty block context span/query")
		}
		groups[p.QueryLength] = append(groups[p.QueryLength], c)
	}
	for q := 0; q <= b.BlockSize; q++ {
		spans := groups[q]
		slices.SortFunc(spans, func(a, b Span) int { return a.Min - b.Min })
		next := 0
		if q == 0 {
			next = 1
		}
		for _, c := range spans {
			if c.Min != next {
				return fmt.Errorf("block coverage gap/overlap for query %d", q)
			}
			next = c.Max + 1
		}
		if next != context-q+1 {
			return fmt.Errorf("incomplete block coverage for query %d", q)
		}
	}
	return nil
}

func rejectLegacyBlockJSON(data []byte, version int) error {
	if version < LegacyVersion || version >= BlockDraftVersion {
		return nil
	}
	var root any
	if err := json.Unmarshal(data, &root); err != nil {
		return err
	}
	var visit func(any) error
	visit = func(value any) error {
		switch v := value.(type) {
		case map[string]any:
			for key, child := range v {
				if strings.EqualFold(key, "block") || strings.EqualFold(key, "attention") {
					return fmt.Errorf("block/attention fields require version 7")
				}
				if err := visit(child); err != nil {
					return err
				}
			}
		case []any:
			for _, child := range v {
				if err := visit(child); err != nil {
					return err
				}
			}
		}
		return nil
	}
	return visit(root)
}
