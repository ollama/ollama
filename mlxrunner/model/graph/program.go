package graph

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	contract "github.com/ollama/ollama/model/graph"
)

func (m *Model) callProfile(profile contract.Profile, inputs []*mlx.Array) ([]*mlx.Array, error) {
	if len(inputs) != len(profile.Inputs) {
		return nil, fmt.Errorf("graph profile input count mismatch")
	}
	if profile.Program == nil {
		return m.callFunction(contract.Function{File: profile.File, InputCount: len(profile.Inputs), OutputCount: len(profile.Outputs)}, inputs)
	}
	slots := slices.Clone(inputs)
	for i, step := range profile.Program.Steps {
		args, err := programInputs(slots, step.Inputs)
		if err != nil {
			return nil, fmt.Errorf("graph step %d: %w", i, err)
		}
		call, scan := step.Call, step.Scan
		if sel := step.Select; sel != nil {
			if sel.Input < 0 || sel.Input >= len(args) || sel.Axis < 0 || sel.Axis >= args[sel.Input].NumDims() {
				return nil, fmt.Errorf("graph step %d: invalid selection dimension", i)
			}
			size, found := args[sel.Input].Dim(sel.Axis), false
			for _, c := range sel.Cases {
				if size >= c.Min && size <= c.Max {
					if found {
						return nil, fmt.Errorf("graph step %d: ambiguous selection", i)
					}
					call, scan, found = c.Call, c.Scan, true
				}
			}
			if !found {
				return nil, fmt.Errorf("graph step %d: no selection for dimension %d", i, size)
			}
		}
		var result []*mlx.Array
		switch {
		case call != nil && scan == nil:
			result, err = m.callFunction(*call, args)
		case scan != nil && call == nil:
			result, err = m.callScan(*scan, args)
		default:
			err = fmt.Errorf("invalid graph operation")
		}
		if err != nil {
			return nil, fmt.Errorf("graph step %d: %w", i, err)
		}
		slots = append(slots, result...)
	}
	return programInputs(slots, profile.Program.Outputs)
}

func programInputs(slots []*mlx.Array, refs []int) ([]*mlx.Array, error) {
	inputs := make([]*mlx.Array, len(refs))
	for i, ref := range refs {
		if ref < 0 || ref >= len(slots) || slots[ref] == nil {
			return nil, fmt.Errorf("invalid graph slot %d", ref)
		}
		inputs[i] = slots[ref]
	}
	return inputs, nil
}

func (m *Model) callFunction(f contract.Function, inputs []*mlx.Array) ([]*mlx.Array, error) {
	var call arrayCall
	if m.packed != nil {
		call = m.calls[f.File]
	} else if fn := m.functions[f.File]; fn != nil {
		call = fn.CallCompiled
	}
	if call == nil || len(inputs) != f.InputCount {
		return nil, fmt.Errorf("graph function %s missing or input count mismatch", f.File)
	}
	for _, input := range inputs {
		if input == nil {
			return nil, fmt.Errorf("graph function %s has nil input", f.File)
		}
	}
	result, err := call(inputs...)
	if err != nil {
		return nil, fmt.Errorf("graph function %s: %w", f.File, err)
	}
	if len(result) != f.OutputCount {
		return nil, fmt.Errorf("graph function %s output count mismatch", f.File)
	}
	return result, nil
}

func (m *Model) callScan(scan contract.Scan, inputs []*mlx.Array) ([]*mlx.Array, error) {
	if scan.StateInput < 0 || scan.StateInput >= len(inputs) || inputs[scan.StateInput] == nil ||
		scan.ValueOutput < 0 || scan.ValueOutput >= 2 || scan.StateOutput < 0 || scan.StateOutput >= 2 || scan.ValueOutput == scan.StateOutput {
		return nil, fmt.Errorf("invalid graph scan state contract")
	}
	prepared, err := m.callFunction(scan.Prepare, inputs)
	if err != nil {
		return nil, err
	}
	length := 0
	for i, a := range prepared {
		if a == nil || scan.Axis < 0 || scan.Axis >= a.NumDims() {
			return nil, fmt.Errorf("invalid graph scan sequence axis")
		}
		if i == 0 {
			length = a.Dim(scan.Axis)
		}
		if a.Dim(scan.Axis) != length {
			return nil, fmt.Errorf("graph scan sequence lengths differ")
		}
	}
	if length < 1 {
		return nil, fmt.Errorf("graph scan requires nonempty sequences")
	}
	state := inputs[scan.StateInput]
	shape, dtype := state.Dims(), state.DType()
	states, values := []*mlx.Array{state}, make([]*mlx.Array, 0, length)
	args := make([]*mlx.Array, len(prepared)+1)
	for row := range length {
		for i, a := range prepared {
			start, stop := make([]int32, a.NumDims()), make([]int32, a.NumDims())
			for j, dim := range a.Dims() {
				stop[j] = int32(dim)
			}
			start[scan.Axis], stop[scan.Axis] = int32(row), int32(row+1)
			args[i] = mlx.SliceStartStop(a, start, stop)
		}
		args[len(prepared)] = state
		result, err := m.callFunction(scan.Body, args)
		if err != nil {
			return nil, err
		}
		state = result[scan.StateOutput]
		value := result[scan.ValueOutput]
		if state == nil || state.DType() != dtype || !slices.Equal(state.Dims(), shape) {
			return nil, fmt.Errorf("graph scan changed carried state shape/dtype")
		}
		if value == nil || scan.Axis >= value.NumDims() || value.Dim(scan.Axis) != 1 {
			return nil, fmt.Errorf("graph scan body must return length-one values")
		}
		states, values = append(states, state), append(values, value)
	}
	return []*mlx.Array{mlx.Concatenate(values, scan.Axis), state, mlx.Stack(states, 0)}, nil
}
