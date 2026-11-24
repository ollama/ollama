package graph

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

// Program orders archived functions and engine effects in append-only SSA slots.
type Program struct {
	Steps   []Step `json:"steps"`
	Outputs []int  `json:"outputs"`
}

type Step struct {
	Inputs    []int      `json:"inputs"`
	Call      *Function  `json:"call,omitempty"`
	Select    *Selection `json:"select,omitempty"`
	Scan      *Scan      `json:"scan,omitempty"`
	Effect    *Effect    `json:"effect,omitempty"`
	Recurrent *Recurrent `json:"recurrent,omitempty"`
	Range     *Range     `json:"range,omitempty"`
	Attention *Attention `json:"attention,omitempty"`
}

// Range produces U32[dimension, width] indices from an input's current shape.
type Range struct {
	Axis  int `json:"axis"`
	Width int `json:"width"`
}

// Effect references a declared cache name, never a captured owner or callback.
// attention_update consumes new K/V and appends exactly two active K/V slots.
type Effect struct {
	Kind  string `json:"kind"`
	Cache string `json:"cache"`
}

// Function is one archived leaf's ordered array signature.
type Function struct {
	File        string `json:"file"`
	SHA256      string `json:"sha256"`
	Shapeless   bool   `json:"shapeless,omitempty"`
	Compile     string `json:"compile,omitempty"` // V6 execution policy, independent of archive Shapeless.
	InputCount  int    `json:"input_count"`
	OutputCount int    `json:"output_count"`
}

type Selection struct {
	Input int    `json:"input"`
	Axis  int    `json:"axis"`
	Cases []Case `json:"cases"`
}

type Case struct {
	Min  int       `json:"min"`
	Max  int       `json:"max"`
	Call *Function `json:"call,omitempty"`
	Scan *Scan     `json:"scan,omitempty"`
}

// Scan prepares full sequences, slices length-one rows, and carries one state.
// Its outputs are concatenated values, final state, and initial+updated states.
type Scan struct {
	Prepare     Function `json:"prepare"`
	Body        Function `json:"body"`
	Axis        int      `json:"axis"`
	StateInput  int      `json:"state_input"`
	ValueOutput int      `json:"value_output"`
	StateOutput int      `json:"state_output"`
}

// GraphFunctions returns unique leaves in first-use order. Validate first to
// reject conflicting definitions of a filename rather than hiding a conflict.
func (d Descriptor) GraphFunctions() []Function {
	var result []Function
	seen := map[string]bool{}
	for _, f := range d.graphFunctions() {
		if !seen[f.File] {
			result = append(result, f)
			seen[f.File] = true
		}
	}
	return result
}

func (d Descriptor) graphFunctions() []Function {
	var result []Function
	if p := d.Preparation; p != nil {
		f := Function{File: p.File, SHA256: p.SHA256, InputCount: len(p.Inputs), OutputCount: len(p.Outputs)}
		if d.nativePrograms() {
			f.Compile = "raw"
		}
		result = append(result, f)
	}
	for _, p := range d.profiles() {
		result = append(result, p.functions()...)
	}
	return result
}

func (d Descriptor) profiles() []Profile {
	profiles := slices.Clone(d.Forward)
	profiles = append(profiles, d.Verify...)
	profiles = append(profiles, d.Head)
	if d.Draft != nil {
		profiles = append(profiles, d.Draft.Forward...)
		if b := d.Draft.Block; b != nil {
			profiles = append(profiles, b.Head)
			for _, p := range b.Forward {
				profiles = append(profiles, p.profile())
			}
			profiles = append(profiles, b.BeforeChoose...)
			profiles = append(profiles, b.AfterChoose...)
		}
	}
	return profiles
}

func (p Profile) functions() []Function {
	if p.Program == nil {
		return []Function{{File: p.File, SHA256: p.SHA256, Shapeless: p.Shapeless, InputCount: len(p.Inputs), OutputCount: len(p.Outputs)}}
	}
	var result []Function
	leaf := func(call *Function, scan *Scan) {
		if call != nil {
			result = append(result, *call)
		}
		if scan != nil {
			result = append(result, scan.Prepare, scan.Body)
		}
	}
	for _, step := range p.Program.Steps {
		leaf(step.Call, step.Scan)
		if step.Attention != nil {
			for _, c := range step.Attention.Cases {
				result = append(result, c.Call)
			}
		}
		if step.Recurrent != nil {
			result = append(result, step.Recurrent.functions()...)
		}
		if step.Select != nil {
			for _, c := range step.Select.Cases {
				leaf(c.Call, c.Scan)
			}
		}
	}
	return result
}

const (
	maxProgramSteps  = 8192
	maxFunctionPorts = 32768 // Weights, preparation outputs, and state/control ports.
	maxProgramSlots  = 65536
	maxProgramRefs   = 1 << 20
)

func rejectLegacyNativeJSON(data []byte, version int) error {
	if version < LegacyVersion || version >= NativeVersion {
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
				if strings.EqualFold(key, "range") {
					return fmt.Errorf("shape ranges require version 6")
				}
				if strings.EqualFold(key, "compile") {
					return fmt.Errorf("compilation policy requires version 6")
				}
				if strings.EqualFold(key, "effect") {
					return fmt.Errorf("cache effects require version 6")
				}
				if strings.EqualFold(key, "recurrent") {
					// Cache.Recurrent is a legacy state name, not a recipe.
					if _, stateName := child.(string); !stateName {
						return fmt.Errorf("recurrent recipes require version 6")
					}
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

func (p Profile) validateProgram(context int) error {
	if err := p.validateQuery(context); err != nil {
		return err
	}
	if p.Program == nil {
		if p.File == "" || p.SHA256 == "" {
			return fmt.Errorf("profile requires exactly one file or program")
		}
		lo, hi := p.queryBounds()
		if lo != hi && !p.Shapeless {
			return fmt.Errorf("ranged file requires shapeless")
		}
		return nil
	}
	if p.File != "" || p.SHA256 != "" {
		return fmt.Errorf("profile requires exactly one file or program")
	}
	if len(p.Program.Steps) == 0 || len(p.Program.Steps) > maxProgramSteps {
		return fmt.Errorf("program step count limit")
	}
	if len(p.Inputs) > maxFunctionPorts || len(p.Outputs) > maxFunctionPorts {
		return fmt.Errorf("program port count limit")
	}
	slots, refs, operations := len(p.Inputs), len(p.Program.Outputs), len(p.Program.Steps)
	for i, s := range p.Program.Steps {
		refs += len(s.Inputs)
		if len(s.Inputs) > maxFunctionPorts || refs > maxProgramRefs {
			return fmt.Errorf("program reference count limit")
		}
		for _, ref := range s.Inputs {
			if ref < 0 || ref >= slots {
				return fmt.Errorf("step %d: invalid backward reference %d", i, ref)
			}
		}
		if s.Select != nil {
			operations += len(s.Select.Cases)
		}
		if s.Attention != nil {
			operations += len(s.Attention.Cases)
			for _, c := range s.Attention.Cases {
				refs += c.Call.InputCount + c.Call.OutputCount
			}
			if refs > maxProgramRefs {
				return fmt.Errorf("program reference count limit")
			}
		}
		if r := s.Recurrent; r != nil {
			operations += len(r.Short) + len(r.Capture) + len(r.Long) + 2
		}
		if operations > maxProgramSteps {
			return fmt.Errorf("program operation count limit")
		}
		count, err := p.validateStep(s, context)
		if err != nil {
			return fmt.Errorf("step %d: %w", i, err)
		}
		if s.Recurrent != nil {
			for _, f := range s.Recurrent.functions() {
				refs += f.InputCount + f.OutputCount
			}
			if refs > maxProgramRefs {
				return fmt.Errorf("program reference count limit")
			}
		}
		slots += count
		if slots > maxProgramSlots {
			return fmt.Errorf("program slot count limit")
		}
	}
	if len(p.Program.Outputs) != len(p.Outputs) {
		return fmt.Errorf("program output count mismatch")
	}
	for _, ref := range p.Program.Outputs {
		if ref < 0 || ref >= slots {
			return fmt.Errorf("program output reference %d out of bounds", ref)
		}
	}
	return nil
}

func (f Function) validate(inputs int) error {
	if !validMember(f.File) {
		return fmt.Errorf("invalid function member %q", f.File)
	}
	if !strings.HasSuffix(f.File, ".mlxfn") {
		return fmt.Errorf("invalid graph member suffix")
	}
	if !validDigest(f.SHA256) {
		return fmt.Errorf("invalid digest for %s", f.File)
	}
	if f.InputCount < 0 || f.InputCount > maxFunctionPorts || f.InputCount != inputs {
		return fmt.Errorf("function input count mismatch/limit")
	}
	if f.OutputCount < 1 || f.OutputCount > maxFunctionPorts {
		return fmt.Errorf("function output count limit")
	}
	return nil
}

func (p Profile) validateStep(s Step, context int) (int, error) {
	if s.Attention != nil {
		if s.Call != nil || s.Select != nil || s.Scan != nil || s.Effect != nil || s.Recurrent != nil || s.Range != nil {
			return 0, fmt.Errorf("step requires exactly one operation")
		}
		return 1, s.Attention.validate(len(s.Inputs), context)
	}
	if s.Range != nil {
		if s.Call != nil || s.Select != nil || s.Scan != nil || s.Effect != nil || s.Recurrent != nil {
			return 0, fmt.Errorf("step requires exactly one operation")
		}
		if len(s.Inputs) != 1 || s.Range.Axis < 0 || s.Range.Axis >= 8 || s.Range.Width < 1 || s.Range.Width > maxFunctionPorts || int64(context)*int64(s.Range.Width) > 1<<31-1 {
			return 0, fmt.Errorf("invalid shape range operands or bounds")
		}
		return 1, nil
	}
	if s.Recurrent != nil {
		if s.Call != nil || s.Select != nil || s.Scan != nil || s.Effect != nil {
			return 0, fmt.Errorf("step requires exactly one operation")
		}
		if len(s.Inputs) != 6 {
			return 0, fmt.Errorf("recurrent requires exactly six inputs")
		}
		return 1, s.Recurrent.validate(context)
	}
	if s.Effect != nil {
		if s.Call != nil || s.Select != nil || s.Scan != nil {
			return 0, fmt.Errorf("step requires exactly one operation")
		}
		switch s.Effect.Kind {
		case "attention_update":
			if len(s.Inputs) != 2 {
				return 0, fmt.Errorf("attention_update requires exactly two inputs")
			}
			return 2, nil
		case "recurrent_read", "recurrent_write":
			if len(s.Inputs) != 1 {
				return 0, fmt.Errorf("%s requires exactly one input", s.Effect.Kind)
			}
			if s.Effect.Kind == "recurrent_write" {
				return 1, nil
			}
			return 2, nil
		default:
			return 0, fmt.Errorf("unsupported effect kind %q", s.Effect.Kind)
		}
	}
	if s.Select == nil {
		return validateLeaf(s.Call, s.Scan, len(s.Inputs))
	}
	if s.Call != nil || s.Scan != nil {
		return 0, fmt.Errorf("step requires exactly one operation")
	}
	sel := s.Select
	if sel.Input < 0 || sel.Input >= len(s.Inputs) {
		return 0, fmt.Errorf("invalid selection input")
	}
	if sel.Axis < 0 || sel.Axis >= 8 {
		return 0, fmt.Errorf("invalid selection axis")
	}
	if len(sel.Cases) == 0 || len(sel.Cases) > maxProgramSteps {
		return 0, fmt.Errorf("selection case count limit")
	}
	cases := slices.Clone(sel.Cases)
	slices.SortFunc(cases, func(a, b Case) int { return a.Min - b.Min })
	lo, hi := p.queryBounds()
	next, previous, count := lo, 0, 0
	for _, c := range cases {
		if c.Min < 1 || c.Min > c.Max || c.Max > 1<<24 {
			return 0, fmt.Errorf("invalid selection interval")
		}
		if c.Min <= previous {
			return 0, fmt.Errorf("selection interval overlap")
		}
		previous = c.Max
		n, err := validateLeaf(c.Call, c.Scan, len(s.Inputs))
		if err != nil {
			return 0, err
		}
		if count != 0 && count != n {
			return 0, fmt.Errorf("selection output count mismatch")
		}
		count = n
		a, b := max(lo, c.Min), min(hi, c.Max)
		if a <= b {
			if a != next {
				return 0, fmt.Errorf("selection coverage gap")
			}
			next = b + 1
		}
	}
	if next != hi+1 {
		return 0, fmt.Errorf("incomplete selection coverage")
	}
	return count, nil
}

func validateLeaf(call *Function, scan *Scan, inputs int) (int, error) {
	if (call == nil) == (scan == nil) {
		return 0, fmt.Errorf("require exactly one call or scan")
	}
	if call != nil {
		return call.OutputCount, call.validate(inputs)
	}
	if scan.Axis < 0 || scan.Axis >= 8 {
		return 0, fmt.Errorf("invalid scan axis")
	}
	if scan.StateInput < 0 || scan.StateInput >= inputs {
		return 0, fmt.Errorf("invalid scan state input")
	}
	if scan.ValueOutput < 0 || scan.ValueOutput >= 2 || scan.StateOutput < 0 || scan.StateOutput >= 2 || scan.ValueOutput == scan.StateOutput {
		return 0, fmt.Errorf("invalid scan output indices")
	}
	if err := scan.Prepare.validate(inputs); err != nil {
		return 0, fmt.Errorf("scan prepare: %w", err)
	}
	if err := scan.Body.validate(scan.Prepare.OutputCount + 1); err != nil {
		return 0, fmt.Errorf("scan body: %w", err)
	}
	if scan.Body.OutputCount != 2 {
		return 0, fmt.Errorf("scan body requires exactly two outputs")
	}
	return 3, nil
}
