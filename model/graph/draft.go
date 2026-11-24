package graph

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

// Draft declares an inline component; Block separates DFlash2 from MTP forwarding.
type Draft struct {
	Method       string     `json:"method"`
	Conditioning string     `json:"conditioning"`
	States       []State    `json:"states"`
	Caches       []Cache    `json:"caches"`
	Forward      []Profile  `json:"forward"`
	Block        *BlockSpec `json:"block,omitempty"`
}

// SelectVerification selects a target capture using the target's planned histories.
func (d Descriptor) SelectVerification(query int, extents map[string]int) (Profile, error) {
	if d.Version != MTPVersion && !d.nativePrograms() {
		return Profile{}, fmt.Errorf("verification requires version 5, 6 or 7")
	}
	d.Forward = d.Verify
	p, err := d.SelectForwardExtents(query, extents)
	if err != nil {
		return Profile{}, fmt.Errorf("verification: %w", err)
	}
	return p, nil
}

// SelectDraft uses the draft's independent planned histories, not target caches.
func (d Descriptor) SelectDraft(query int, extents map[string]int) (Profile, error) {
	if (d.Version != MTPVersion && !d.nativePrograms()) || d.Draft == nil {
		return Profile{}, fmt.Errorf("draft requires version 5, 6 or 7 and a draft declaration")
	}
	d.Forward, d.States, d.Caches = d.Draft.Forward, d.Draft.States, d.Draft.Caches
	p, err := d.SelectForwardExtents(query, extents)
	if err != nil {
		return Profile{}, fmt.Errorf("draft: %w", err)
	}
	return p, nil
}

func (d Descriptor) validateMTP(weights map[string]Weight, states map[string]State) error {
	if err := d.validateMTPProfiles(d.Forward, "forward", states, weights, d.nativePrograms()); err != nil {
		return err
	}
	if len(d.Verify) > 0 {
		if err := d.validateMTPProfiles(d.Verify, "verification", states, weights, d.Draft != nil); err != nil {
			return err
		}
	}
	h := d.Head
	if d.nativePrograms() {
		for _, s := range h.Program.Steps {
			if s.Effect != nil || s.Recurrent != nil || s.Attention != nil {
				return fmt.Errorf("head forbids cache effects")
			}
		}
	}
	if h.QueryLength != 1 || h.Selector != nil || !samePorts(h.Outputs, []Port{{Role: "logits", Name: "logits"}}) {
		return fmt.Errorf("unsupported head contract")
	}
	allowed := map[Port]bool{{Role: "hidden", Name: "hidden"}: true}
	for name := range weights {
		allowed[Port{Role: "weight", Name: name}] = true
	}
	if d.nativePrograms() && d.Preparation != nil {
		for _, p := range d.Preparation.Outputs {
			allowed[Port{Role: "prepared", Name: p.Name}] = true
		}
	}
	if len(h.Inputs) < 2 || !validPorts(h.Inputs, allowed, []Port{{Role: "hidden", Name: "hidden"}}) {
		return fmt.Errorf("invalid head ports")
	}
	if d.Draft == nil {
		return nil
	}
	if d.Draft.Block != nil {
		return d.validateBlock(weights)
	}
	if d.Draft.Method != "mtp" {
		return fmt.Errorf("unsupported draft method %q", d.Draft.Method)
	}
	if d.Draft.Conditioning != "normalized_hidden" {
		return fmt.Errorf("unsupported draft conditioning %q", d.Draft.Conditioning)
	}
	if len(d.Verify) == 0 {
		return fmt.Errorf("draft requires complete target verification coverage")
	}
	lo, hi := h.queryBounds()
	if lo != 1 || hi != d.ContextLength {
		return fmt.Errorf("incomplete head coverage")
	}
	d.Forward, d.States, d.Caches = d.Draft.Forward, d.Draft.States, d.Draft.Caches
	states, err := d.validateStates()
	if err != nil {
		return fmt.Errorf("draft: %w", err)
	}
	return d.validateMTPProfiles(d.Forward, "draft", states, weights, true)
}

func (d Descriptor) validateMTPProfiles(profiles []Profile, role string, states map[string]State, weights map[string]Weight, complete bool) error {
	if len(profiles) == 0 || len(profiles) > 128 {
		return fmt.Errorf("%s binding count limit", role)
	}
	required := []Port{{Role: "tokens", Name: "tokens"}, {Role: "positions", Name: "positions"}}
	if d.nativePrograms() {
		// The runtime binds offset as I32[1] and preserves [1,Q,H] hidden/conditioning.
		required[1] = Port{Role: "offset", Name: "offset"}
	}
	outputs := []Port{{Role: "hidden", Name: "hidden"}}
	if d.Version == BlockDraftVersion && d.Draft != nil && d.Draft.Block != nil && role != "draft" {
		outputs = append(outputs, Port{Role: "aux_hidden", Name: "aux_hidden"})
	}
	if role == "draft" {
		required = append(required, Port{Role: "conditioning", Name: "hidden"})
	}
	for _, s := range d.States {
		if d.nativePrograms() {
			continue
		}
		required = append(required, Port{Role: "state", Name: s.Name})
		outputs = append(outputs, Port{Role: "state", Name: s.Name})
		if s.HistoryAxis != nil {
			required = append(required, Port{Role: "history_write", Name: s.Name}, Port{Role: "history_positions", Name: s.Name})
		}
	}
	if role == "verification" && !d.nativePrograms() {
		for _, c := range d.Caches {
			if c.Kind == "recurrent" {
				outputs = append(outputs, Port{Role: "boundary", Name: c.Conv}, Port{Role: "boundary", Name: c.Recurrent})
			}
		}
	}
	allowed := map[Port]bool{}
	if d.nativePrograms() {
		allowed[Port{Role: "shape", Name: "tokens"}] = true
	}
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
	var owners map[string]string
	if d.nativePrograms() {
		owners = make(map[string]string, len(d.Caches))
		for _, c := range d.Caches {
			owners[c.Name] = c.Kind
		}
	}
	for _, p := range profiles {
		if p.Program == nil && !p.Shapeless {
			return fmt.Errorf("%s requires shapeless file", role)
		}
		if !validPorts(p.Inputs, allowed, required) || !samePorts(p.Outputs, outputs) {
			return fmt.Errorf("invalid %s ports", role)
		}
		if d.nativePrograms() {
			if err := p.validateEffects(d.Caches, owners, d.ContextLength); err != nil {
				return fmt.Errorf("%s: %w", role, err)
			}
			lo, hi := p.queryBounds()
			if err := p.validateAttentionCases(d.Caches, d.ContextLength, lo, hi, lo, hi); err != nil {
				return fmt.Errorf("%s: %w", role, err)
			}
		}
		if sel := p.Selector; sel != nil {
			if states[sel.State].HistoryAxis == nil || sel.MinExtent < 1 || sel.MinExtent > sel.MaxExtent || sel.MaxExtent > d.ContextLength {
				return fmt.Errorf("invalid %s history selector", role)
			}
			lo, hi := p.queryBounds()
			_, upper, err := d.historyBounds(sel.State, hi)
			if err != nil {
				return err
			}
			if sel.MinExtent < lo || sel.MaxExtent > upper {
				return fmt.Errorf("%s selector interval outside reachable extent", role)
			}
		}
	}
	if err := d.validateRangeCoverage(profiles, complete, role != "verification"); err != nil {
		return fmt.Errorf("%s: %w", role, err)
	}
	return nil
}

func (p Profile) validateEffects(caches []Cache, owners map[string]string, context int) error {
	phase, priorDelta := map[string]int{}, map[string]int{}
	history := map[string]int{}
	slots := len(p.Inputs)
	for i, s := range p.Program.Steps {
		count, err := p.validateStep(s, context)
		if err != nil {
			return fmt.Errorf("step %d: %w", i, err)
		}
		start := slots
		slots += count
		if a := s.Attention; a != nil {
			if owners[a.Cache] != "kv" && owners[a.Cache] != "rotating_kv" {
				return fmt.Errorf("step %d: unknown attention cache %q", i, a.Cache)
			}
			if phase[a.Cache] != 3 {
				return fmt.Errorf("step %d: attention requires preceding attention_update for cache %q", i, a.Cache)
			}
			if s.Inputs[1] != history[a.Cache] || s.Inputs[2] != history[a.Cache]+1 {
				return fmt.Errorf("step %d: attention K/V must be matching attention_update outputs for cache %q", i, a.Cache)
			}
			continue
		}
		if s.Recurrent != nil {
			name := s.Recurrent.Cache
			if owners[name] != "recurrent" {
				return fmt.Errorf("step %d: recurrent requires recurrent cache %q", i, name)
			}
			if phase[name] != 1 {
				return fmt.Errorf("step %d: recurrent requires one preceding recurrent_read for cache %q", i, name)
			}
			if s.Inputs[5] != priorDelta[name] {
				return fmt.Errorf("step %d: recurrent prior delta must be matching recurrent_read output for cache %q", i, name)
			}
			phase[name] = 2
			continue
		}
		if s.Effect == nil {
			continue
		}
		name := s.Effect.Cache
		switch s.Effect.Kind {
		case "attention_update":
			if owners[name] == "" {
				return fmt.Errorf("step %d: unknown attention cache %q", i, name)
			}
			if owners[name] != "kv" && owners[name] != "rotating_kv" {
				return fmt.Errorf("step %d: attention_update requires kv cache %q", i, name)
			}
			if phase[name] != 0 {
				return fmt.Errorf("step %d: duplicate attention_update for cache %q", i, name)
			}
			phase[name] = 3
			history[name] = start
		case "recurrent_read":
			if owners[name] != "recurrent" {
				return fmt.Errorf("step %d: recurrent_read requires recurrent cache %q", i, name)
			}
			if phase[name] != 0 {
				return fmt.Errorf("step %d: duplicate/out-of-order recurrent_read for cache %q", i, name)
			}
			phase[name], priorDelta[name] = 1, start+1
		case "recurrent_write":
			if owners[name] != "recurrent" {
				return fmt.Errorf("step %d: recurrent_write requires recurrent cache %q", i, name)
			}
			if phase[name] != 2 {
				return fmt.Errorf("step %d: recurrent_write requires one preceding recurrent for cache %q", i, name)
			}
			phase[name] = 3
		}
	}
	for _, c := range caches {
		if phase[c.Name] != 3 {
			if c.Kind == "recurrent" {
				return fmt.Errorf("missing recurrent_read/recurrent/recurrent_write for cache %q", c.Name)
			}
			return fmt.Errorf("missing attention_update for cache %q", c.Name)
		}
	}
	return nil
}

func rejectLegacyMTPJSON(data []byte, version int) error {
	if version < LegacyVersion || version >= MTPVersion {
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
				switch strings.ToLower(key) {
				case "verify", "draft", "program", "min_query_length", "max_query_length":
					return fmt.Errorf("MTP fields require version 5")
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

func validPorts(ports []Port, allowed map[Port]bool, required []Port) bool {
	seen := map[Port]bool{}
	for _, p := range ports {
		if seen[p] || !allowed[p] {
			return false
		}
		seen[p] = true
	}
	for _, p := range required {
		if !seen[p] {
			return false
		}
	}
	return true
}

// AcceptsQuery tests the declared query interval, or the exact trace length.
// The profile must belong to a validated descriptor.
func (p Profile) AcceptsQuery(query int) bool {
	lo, hi := p.queryBounds()
	return query > 0 && query >= lo && query <= hi
}

func (p Profile) queryBounds() (int, int) {
	if p.MinQueryLength == 0 && p.MaxQueryLength == 0 {
		return p.QueryLength, p.QueryLength
	}
	return p.MinQueryLength, p.MaxQueryLength
}

func (p Profile) validateQuery(context int) error {
	lo, hi := p.queryBounds()
	if lo < 1 || lo > p.QueryLength || p.QueryLength > hi || hi > context {
		return fmt.Errorf("invalid query range/trace length")
	}
	return nil
}

// Sweep query endpoints, not every possible depth. Within each slab the
// reachable history union is an interval, so one interval check suffices.
func (d Descriptor) validateRangeCoverage(profiles []Profile, complete, requireDecode bool) error {
	bounds := []int{1, d.ContextLength + 1}
	for _, p := range profiles {
		lo, hi := p.queryBounds()
		bounds = append(bounds, lo, hi+1)
	}
	slices.Sort(bounds)
	bounds = slices.Compact(bounds)
	for i := 0; i+1 < len(bounds); i++ {
		lo, hi := bounds[i], bounds[i+1]-1
		var group []Profile
		for _, p := range profiles {
			if p.AcceptsQuery(lo) {
				group = append(group, p)
			}
		}
		if len(group) == 0 {
			if complete || requireDecode && lo == 1 {
				return fmt.Errorf("query coverage gap at %d", lo)
			}
			continue
		}
		if len(group) == 1 && group[0].Selector == nil {
			continue
		}
		first := group[0].Selector
		if first == nil {
			return fmt.Errorf("coverage overlap/inconsistent selector identity at query %d", lo)
		}
		_, upper, err := d.historyBounds(first.State, hi)
		if err != nil {
			return err
		}
		var intervals [][2]int
		for _, p := range group {
			if p.Selector == nil || p.Selector.State != first.State {
				return fmt.Errorf("coverage overlap/inconsistent selector identity at query %d", lo)
			}
			a, b := max(lo, p.Selector.MinExtent), min(upper, p.Selector.MaxExtent)
			if a <= b {
				intervals = append(intervals, [2]int{a, b})
			}
		}
		slices.SortFunc(intervals, func(a, b [2]int) int { return a[0] - b[0] })
		next := lo
		for _, interval := range intervals {
			if interval[0] != next {
				return fmt.Errorf("history coverage gap/overlap at query %d", lo)
			}
			next = interval[1] + 1
		}
		if next != upper+1 {
			return fmt.Errorf("incomplete history coverage at query %d", lo)
		}
	}
	return nil
}
