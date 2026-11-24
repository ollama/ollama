package graph

import (
	"fmt"
	"slices"
	"sync"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
	contract "github.com/ollama/ollama/model/graph"
)

type arrayCall func(...*mlx.Array) ([]*mlx.Array, error)

type boundContext struct {
	batch                    *batch.Batch
	caches                   []cache.Cache
	histories                map[string]*nn.KVHistory
	writeOffset, writeLength int
}

type effectCall func(*boundContext, []*mlx.Array) ([]*mlx.Array, error)

type boundInputs struct {
	tokens, offset, hidden, conditioning                 *mlx.Array
	shape                                                *mlx.Array
	features, blockOffset, logits, anchor                *mlx.Array
	candidates, chooseIDs, chosen, probabilities, scores *mlx.Array
	featureShape                                         *mlx.Array
}

// A bound program borrows static arrays and callables from the model owner.
// Only its pool is mutable; request context never enters a retained frame.
type boundProgram struct {
	initial                           []*mlx.Array
	dynamic                           []boundPort
	steps                             []boundStep
	outputs                           []int
	slotCount, argCount, scanArgCount int
	recurrentCount                    int
	pool                              sync.Pool
}

type boundFrame struct {
	slots, args, scanArgs []*mlx.Array
	values, states        []*mlx.Array
	recurrent             []boundRecurrentState
	histories             map[string]*nn.KVHistory
}

type boundPort struct {
	slot, input int
}

type boundStep struct {
	inputs          []int
	start, end      int
	leaf            boundLeaf
	selection       *boundSelection
	effect          effectCall
	effectName      string
	recurrentOwner  *boundRecurrentOwner
	recurrent       *boundRecurrent
	recurrentEffect string
	indexRange      *contract.Range
	attention       *boundAttention
}

type boundLeaf struct {
	function boundFunction
	scan     *boundScan
}

type boundSelection struct {
	input, axis int
	cases       []boundCase
}

type boundCase struct {
	min, max int
	leaf     boundLeaf
}

type boundScan struct {
	prepare, body                              boundFunction
	axis, stateInput, valueOutput, stateOutput int
}

type boundFunction struct {
	name            string
	inputs, outputs int
	call            arrayCall
}

// bindProgram consumes validated metadata and already-resolved call policies.
func bindProgram(profile contract.Profile, weights, prepared map[string]*mlx.Array, functions map[string]arrayCall, effects map[string]effectCall) (*boundProgram, error) {
	return bindProgramWithOwners(profile, weights, prepared, functions, effects, nil)
}

func bindProgramWithOwners(profile contract.Profile, weights, prepared map[string]*mlx.Array, functions map[string]arrayCall, effects map[string]effectCall, owners map[string]boundRecurrentOwner) (*boundProgram, error) {
	if profile.Program == nil {
		return nil, fmt.Errorf("bound graph requires a program")
	}
	p := &boundProgram{initial: make([]*mlx.Array, len(profile.Inputs)), outputs: slices.Clone(profile.Program.Outputs), slotCount: len(profile.Inputs)}
	recurrent := make(map[string]*boundRecurrentOwner, len(owners))
	for name, owner := range owners {
		if owner.index < 0 {
			return nil, fmt.Errorf("invalid recurrent owner index")
		}
		recurrent[name] = &owner
		p.recurrentCount = max(p.recurrentCount, owner.index+1)
	}
	for i, port := range profile.Inputs {
		switch port.Role {
		case "weight":
			p.initial[i] = weights[port.Name]
		case "prepared":
			p.initial[i] = prepared[port.Name]
		default:
			input := -1
			switch port.Role {
			case "tokens":
				input = 0
			case "offset":
				input = 1
			case "hidden":
				input = 2
			case "conditioning":
				input = 3
			case "shape":
				if port.Name == "tokens" {
					input = 4
				} else if port.Name == "features" {
					input = 14
				}
			case "features":
				input = 5
			case "block_offset":
				input = 6
			case "logits":
				input = 7
			case "anchor":
				input = 8
			case "candidates":
				input = 9
			case "choose_ids":
				input = 10
			case "chosen":
				input = 11
			case "probabilities":
				input = 12
			case "scores":
				input = 13
			}
			if input < 0 {
				return nil, fmt.Errorf("unsupported bound input role %q", port.Role)
			}
			p.dynamic = append(p.dynamic, boundPort{slot: i, input: input})
			continue
		}
		if p.initial[i] == nil {
			return nil, fmt.Errorf("missing graph %s %q", port.Role, port.Name)
		}
	}
	for i, step := range profile.Program.Steps {
		bound := boundStep{inputs: slices.Clone(step.Inputs), start: p.slotCount}
		count := 0
		switch {
		case step.Attention != nil:
			var err error
			bound.attention, err = bindAttention(step.Attention, functions)
			if err != nil {
				return nil, fmt.Errorf("graph step %d: %w", i, err)
			}
			count = 1
		case step.Range != nil:
			r := *step.Range
			bound.indexRange = &r
			count = 1
		case step.Recurrent != nil:
			var err error
			bound.recurrent, err = bindRecurrent(step.Recurrent, recurrent[step.Recurrent.Cache], functions)
			if err != nil {
				return nil, fmt.Errorf("graph step %d: %w", i, err)
			}
			count = 1
		case step.Effect != nil:
			switch step.Effect.Kind {
			case "recurrent_read", "recurrent_write":
				bound.recurrentOwner, bound.recurrentEffect = recurrent[step.Effect.Cache], step.Effect.Kind
				if bound.recurrentOwner == nil {
					return nil, fmt.Errorf("graph step %d: missing graph recurrent owner %q", i, step.Effect.Cache)
				}
				count = 1
				if step.Effect.Kind == "recurrent_read" {
					count = 2
				}
			case "attention_update":
				bound.effect, bound.effectName = effects[step.Effect.Cache], step.Effect.Cache
				if bound.effect == nil {
					return nil, fmt.Errorf("graph step %d: missing graph effect %q", i, bound.effectName)
				}
				count = 2
			default:
				return nil, fmt.Errorf("graph step %d: unsupported effect kind %q", i, step.Effect.Kind)
			}
		case step.Select != nil:
			sel := step.Select
			bound.selection = &boundSelection{input: sel.Input, axis: sel.Axis, cases: make([]boundCase, len(sel.Cases))}
			for j, c := range sel.Cases {
				leaf, n, err := p.bindLeaf(c.Call, c.Scan, functions)
				if err != nil {
					return nil, fmt.Errorf("graph step %d case %d: %w", i, j, err)
				}
				bound.selection.cases[j] = boundCase{min: c.Min, max: c.Max, leaf: leaf}
				count = n
			}
		default:
			leaf, n, err := p.bindLeaf(step.Call, step.Scan, functions)
			if err != nil {
				return nil, fmt.Errorf("graph step %d: %w", i, err)
			}
			bound.leaf, count = leaf, n
		}
		p.slotCount += count
		bound.end = p.slotCount
		p.steps = append(p.steps, bound)
		p.argCount = max(p.argCount, len(step.Inputs))
	}
	p.pool.New = func() any {
		f := &boundFrame{slots: make([]*mlx.Array, p.slotCount), args: make([]*mlx.Array, p.argCount), scanArgs: make([]*mlx.Array, p.scanArgCount)}
		f.recurrent = make([]boundRecurrentState, p.recurrentCount)
		f.histories = make(map[string]*nn.KVHistory)
		copy(f.slots, p.initial)
		return f
	}
	return p, nil
}

func (p *boundProgram) bindLeaf(call *contract.Function, scan *contract.Scan, functions map[string]arrayCall) (boundLeaf, int, error) {
	if call != nil {
		f, err := bindFunction(*call, functions)
		return boundLeaf{function: f}, f.outputs, err
	}
	if scan == nil {
		return boundLeaf{}, 0, fmt.Errorf("unsupported bound operation")
	}
	prepare, err := bindFunction(scan.Prepare, functions)
	if err != nil {
		return boundLeaf{}, 0, err
	}
	body, err := bindFunction(scan.Body, functions)
	if err != nil {
		return boundLeaf{}, 0, err
	}
	p.scanArgCount = max(p.scanArgCount, body.inputs)
	return boundLeaf{scan: &boundScan{prepare: prepare, body: body, axis: scan.Axis, stateInput: scan.StateInput, valueOutput: scan.ValueOutput, stateOutput: scan.StateOutput}}, 3, nil
}

func bindFunction(f contract.Function, functions map[string]arrayCall) (boundFunction, error) {
	call := functions[f.File]
	if call == nil {
		return boundFunction{}, fmt.Errorf("missing graph function %q", f.File)
	}
	return boundFunction{name: f.File, inputs: f.InputCount, outputs: f.OutputCount, call: call}, nil
}

func (p *boundProgram) call(context *boundContext, inputs boundInputs) ([]*mlx.Array, error) {
	f := p.pool.Get().(*boundFrame)
	defer func() {
		for _, port := range p.dynamic {
			f.slots[port.slot] = nil
		}
		clear(f.slots[len(p.initial):])
		clear(f.args)
		clear(f.scanArgs)
		clear(f.histories)
		clear(f.values[:cap(f.values)])
		clear(f.states[:cap(f.states)])
		for i := range f.recurrent[:cap(f.recurrent)] {
			f.recurrent[:cap(f.recurrent)][i].clear()
		}
		p.pool.Put(f)
	}()
	if context != nil {
		local := *context
		local.histories = f.histories
		context = &local
	}
	dynamic := [...]*mlx.Array{
		inputs.tokens, inputs.offset, inputs.hidden, inputs.conditioning, inputs.shape,
		inputs.features, inputs.blockOffset, inputs.logits, inputs.anchor, inputs.candidates,
		inputs.chooseIDs, inputs.chosen, inputs.probabilities, inputs.scores, inputs.featureShape,
	}
	for _, port := range p.dynamic {
		if port.input == 4 && dynamic[4] == nil {
			if inputs.tokens == nil || inputs.tokens.NumDims() != 2 {
				return nil, fmt.Errorf("token shape requires a rank-two input")
			}
			dynamic[4] = mlx.FromValues([]int32{int32(inputs.tokens.Dim(0)), int32(inputs.tokens.Dim(1))}, 2)
		}
		if port.input == 14 && dynamic[14] == nil {
			if inputs.features == nil || inputs.features.NumDims() != 3 {
				return nil, fmt.Errorf("feature shape requires a rank-three input")
			}
			dynamic[14] = mlx.FromValues([]int32{int32(inputs.features.Dim(0)), int32(inputs.features.Dim(1)), int32(inputs.features.Dim(2))}, 3)
		}
		f.slots[port.slot] = dynamic[port.input]
		if f.slots[port.slot] == nil {
			return nil, fmt.Errorf("missing graph input at slot %d", port.slot)
		}
	}
	for i := range p.steps {
		step := &p.steps[i]
		args := f.args[:len(step.inputs)]
		for j, ref := range step.inputs {
			args[j] = f.slots[ref]
		}
		out, err := step.invoke(context, f, args)
		if err != nil {
			return nil, fmt.Errorf("graph step %d: %w", i, err)
		}
		copy(f.slots[step.start:step.end], out)
	}
	out := make([]*mlx.Array, len(p.outputs))
	for i, ref := range p.outputs {
		out[i] = f.slots[ref]
	}
	return out, nil
}

func (s *boundStep) invoke(context *boundContext, frame *boundFrame, args []*mlx.Array) ([]*mlx.Array, error) {
	if s.attention != nil {
		return s.attention.invoke(context, args)
	}
	if r := s.indexRange; r != nil {
		if len(args) != 1 || args[0] == nil || r.Axis < 0 || r.Axis >= args[0].NumDims() || r.Width < 1 {
			return nil, fmt.Errorf("invalid bound shape range")
		}
		rows := args[0].Dim(r.Axis)
		if rows < 1 || int64(rows)*int64(r.Width) > 1<<31-1 {
			return nil, fmt.Errorf("bound shape range size limit")
		}
		return []*mlx.Array{mlx.Arange(0, float64(rows*r.Width), 1, mlx.DTypeUint32).Reshape(rows, r.Width)}, nil
	}
	if s.recurrent != nil {
		return s.recurrent.invoke(frame, args)
	}
	if o := s.recurrentOwner; o != nil {
		state := &frame.recurrent[o.index]
		if s.recurrentEffect == "recurrent_read" {
			return o.read(context, state, args)
		}
		return o.write(context, state, args)
	}
	if s.effect != nil {
		out, err := s.effect(context, args)
		if err != nil {
			return nil, fmt.Errorf("graph effect %s: %w", s.effectName, err)
		}
		if len(out) != 2 {
			return nil, fmt.Errorf("graph effect %s output count mismatch", s.effectName)
		}
		if out[0] == nil || out[1] == nil {
			return nil, fmt.Errorf("graph effect %s has nil output", s.effectName)
		}
		return out, nil
	}
	leaf := &s.leaf
	if sel := s.selection; sel != nil {
		if sel.input < 0 || sel.input >= len(args) || sel.axis < 0 || sel.axis >= args[sel.input].NumDims() {
			return nil, fmt.Errorf("invalid selection dimension")
		}
		size := args[sel.input].Dim(sel.axis)
		leaf = nil
		for i := range sel.cases {
			c := &sel.cases[i]
			if size >= c.min && size <= c.max {
				if leaf != nil {
					return nil, fmt.Errorf("ambiguous selection")
				}
				leaf = &c.leaf
			}
		}
		if leaf == nil {
			return nil, fmt.Errorf("no selection for dimension %d", size)
		}
	}
	if leaf.scan != nil {
		return leaf.scan.invoke(frame, args)
	}
	return leaf.function.invoke(args)
}

func (f *boundFunction) invoke(args []*mlx.Array) ([]*mlx.Array, error) {
	if len(args) != f.inputs {
		return nil, fmt.Errorf("graph function %s input count mismatch", f.name)
	}
	for _, a := range args {
		if a == nil {
			return nil, fmt.Errorf("graph function %s has nil input", f.name)
		}
	}
	out, err := f.call(args...)
	if err != nil {
		return nil, fmt.Errorf("graph function %s: %w", f.name, err)
	}
	if len(out) != f.outputs {
		return nil, fmt.Errorf("graph function %s output count mismatch", f.name)
	}
	for _, a := range out {
		if a == nil {
			return nil, fmt.Errorf("graph function %s has nil output", f.name)
		}
	}
	return out, nil
}

func (s *boundScan) invoke(frame *boundFrame, inputs []*mlx.Array) ([]*mlx.Array, error) {
	prepared, err := s.prepare.invoke(inputs)
	if err != nil {
		return nil, err
	}
	length := 0
	for i, a := range prepared {
		if s.axis < 0 || s.axis >= a.NumDims() {
			return nil, fmt.Errorf("invalid graph scan sequence axis")
		}
		if i == 0 {
			length = a.Dim(s.axis)
		}
		if a.Dim(s.axis) != length {
			return nil, fmt.Errorf("graph scan sequence lengths differ")
		}
	}
	if length < 1 {
		return nil, fmt.Errorf("graph scan requires nonempty sequences")
	}
	state := inputs[s.stateInput]
	shape, dtype := state.Dims(), state.DType()
	frame.states = append(frame.states[:0], state)
	frame.values = frame.values[:0]
	args := frame.scanArgs[:len(prepared)+1]
	for row := range length {
		for i, a := range prepared {
			start, stop := make([]int32, a.NumDims()), make([]int32, a.NumDims())
			for j, dim := range a.Dims() {
				stop[j] = int32(dim)
			}
			start[s.axis], stop[s.axis] = int32(row), int32(row+1)
			args[i] = mlx.SliceStartStop(a, start, stop)
		}
		args[len(prepared)] = state
		result, err := s.body.invoke(args)
		if err != nil {
			return nil, err
		}
		state = result[s.stateOutput]
		value := result[s.valueOutput]
		if state.DType() != dtype || !slices.Equal(state.Dims(), shape) {
			return nil, fmt.Errorf("graph scan changed carried state shape/dtype")
		}
		if s.axis >= value.NumDims() || value.Dim(s.axis) != 1 {
			return nil, fmt.Errorf("graph scan body must return length-one values")
		}
		frame.states, frame.values = append(frame.states, state), append(frame.values, value)
	}
	return []*mlx.Array{mlx.Concatenate(frame.values, s.axis), state, mlx.Stack(frame.states, 0)}, nil
}
