package graph

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/cache"
	contract "github.com/ollama/ollama/model/graph"
)

// These operations change structure only; recurrence math stays in archived leaves.
type recurrentArrayOps struct {
	dims        func(*mlx.Array) []int
	dtype       func(*mlx.Array) mlx.DType
	slice       func(*mlx.Array, int, int) *mlx.Array
	contiguous  func(*mlx.Array) *mlx.Array
	concatenate func([]*mlx.Array) *mlx.Array
	cast        func(*mlx.Array, mlx.DType) *mlx.Array
	length      func(int) *mlx.Array
}

func nativeRecurrentArrayOps() recurrentArrayOps {
	return recurrentArrayOps{
		dims: (*mlx.Array).Dims, dtype: (*mlx.Array).DType,
		slice: func(a *mlx.Array, first, last int) *mlx.Array {
			shape := a.Dims()
			start, stop := make([]int32, len(shape)), make([]int32, len(shape))
			for i, n := range shape {
				stop[i] = int32(n)
			}
			start[1], stop[1] = int32(first), int32(last)
			return mlx.SliceStartStop(a, start, stop)
		},
		contiguous:  func(a *mlx.Array) *mlx.Array { return mlx.Contiguous(a, false) },
		concatenate: func(as []*mlx.Array) *mlx.Array { return mlx.Concatenate(as, 1) },
		cast:        func(a *mlx.Array, dtype mlx.DType) *mlx.Array { return a.AsType(dtype) },
		length:      func(n int) *mlx.Array { return mlx.FromValue(n) },
	}
}

type boundRecurrentOwner struct {
	index int
	name  string
	conv  [3]int
	delta [4]int
	dtype mlx.DType
	ops   recurrentArrayOps
}

type boundRecurrentState struct {
	owner               cache.Recurrent
	position, query     int
	read, ready         bool
	prior               *mlx.Array
	splits              []int
	conv, delta, values []*mlx.Array
}

func (s *boundRecurrentState) clear() {
	clear(s.conv[:cap(s.conv)])
	clear(s.delta[:cap(s.delta)])
	clear(s.values[:cap(s.values)])
	s.conv, s.delta, s.values, s.splits = s.conv[:0], s.delta[:0], s.values[:0], s.splits[:0]
	s.prior, s.read, s.ready, s.position, s.query = nil, false, false, 0, 0
	s.owner = nil
}

type boundRecurrent struct {
	owner          *boundRecurrentOwner
	short, capture []boundFunction
	prepare, row   boundFunction
	long           []boundRecurrentCase
}

type boundRecurrentCase struct {
	min, max int
	length   bool
	call     boundFunction
}

func bindRecurrent(r *contract.Recurrent, owner *boundRecurrentOwner, functions map[string]arrayCall) (*boundRecurrent, error) {
	if owner == nil {
		return nil, fmt.Errorf("missing graph recurrent owner %q", r.Cache)
	}
	b := &boundRecurrent{owner: owner}
	for _, bank := range []struct {
		source []contract.Function
		target *[]boundFunction
	}{{r.Short, &b.short}, {r.Capture, &b.capture}} {
		for _, f := range bank.source {
			bound, err := bindFunction(f, functions)
			if err != nil {
				return nil, err
			}
			*bank.target = append(*bank.target, bound)
		}
	}
	var err error
	if b.prepare, err = bindFunction(r.Prepare, functions); err != nil {
		return nil, err
	}
	if b.row, err = bindFunction(r.Row, functions); err != nil {
		return nil, err
	}
	for _, c := range r.Long {
		f, err := bindFunction(c.Call, functions)
		if err != nil {
			return nil, err
		}
		b.long = append(b.long, boundRecurrentCase{min: c.Min, max: c.Max, length: c.Length, call: f})
	}
	return b, nil
}

func (o *boundRecurrentOwner) context(ctx *boundContext) (cache.Recurrent, int, int, error) {
	if ctx == nil || ctx.batch == nil || len(ctx.batch.SeqOffsets) != 1 || len(ctx.batch.SeqQueryLens) != 1 || o.index < 0 || o.index >= len(ctx.caches) {
		return nil, 0, 0, fmt.Errorf("invalid recurrent context")
	}
	position, query := int(ctx.batch.SeqOffsets[0]), int(ctx.batch.SeqQueryLens[0])
	c, ok := ctx.caches[o.index].(cache.Recurrent)
	if !ok || c == nil || position < 0 || query < 1 || ctx.caches[o.index].Offset() != position {
		return nil, 0, 0, fmt.Errorf("recurrent owner/offset mismatch")
	}
	return c, position, query, nil
}

func validateRecurrentSplits(query int, splits []int) error {
	last := 0
	for _, split := range splits {
		if split <= last || split >= query {
			return fmt.Errorf("invalid recurrent snapshot splits")
		}
		last = split
	}
	return nil
}

func (o *boundRecurrentOwner) matches(a *mlx.Array, dtype mlx.DType, shape []int) bool {
	return a != nil && o.ops.dtype(a) == dtype && slices.Equal(o.ops.dims(a), shape)
}

func (o *boundRecurrentOwner) read(ctx *boundContext, s *boundRecurrentState, args []*mlx.Array) ([]*mlx.Array, error) {
	c, position, query, err := o.context(ctx)
	if err != nil {
		return nil, err
	}
	if s.read || len(args) != 1 || args[0] == nil || o.ops.dtype(args[0]) != o.dtype {
		return nil, fmt.Errorf("invalid recurrent read")
	}
	h := c.Get(ctx.batch, o.ops.dtype(args[0]))
	if h == nil {
		return nil, fmt.Errorf("nil recurrent history")
	}
	s.splits = append(s.splits[:0], c.SnapshotSplits(query)...)
	if err := validateRecurrentSplits(query, s.splits); err != nil {
		return nil, err
	}
	if !o.matches(h.ConvState(), o.dtype, o.conv[:]) || !o.matches(h.DeltaState(), mlx.DTypeFloat32, o.delta[:]) {
		return nil, fmt.Errorf("recurrent history shape/dtype mismatch")
	}
	s.prior, s.position, s.query, s.read = h.DeltaState(), position, query, true
	s.owner = c
	return []*mlx.Array{h.ConvState(), h.DeltaState()}, nil
}

func (o *boundRecurrentOwner) write(ctx *boundContext, s *boundRecurrentState, args []*mlx.Array) ([]*mlx.Array, error) {
	c, position, query, err := o.context(ctx)
	if err != nil {
		return nil, err
	}
	if c != s.owner {
		return nil, fmt.Errorf("recurrent owner changed")
	}
	if !s.read || !s.ready || position != s.position || query != s.query || len(args) != 1 || args[0] == nil {
		return nil, fmt.Errorf("invalid recurrent write")
	}
	if !slices.Equal(c.SnapshotSplits(query), s.splits) {
		return nil, fmt.Errorf("recurrent snapshot schedule changed")
	}
	if len(s.conv) != len(s.splits)+1 || len(s.delta) != len(s.conv) {
		return nil, fmt.Errorf("recurrent boundary count mismatch")
	}
	for i := range s.conv {
		if !o.matches(s.conv[i], o.dtype, o.conv[:]) || !o.matches(s.delta[i], mlx.DTypeFloat32, o.delta[:]) {
			return nil, fmt.Errorf("recurrent boundary shape/dtype mismatch")
		}
	}
	c.Put(ctx.batch, s.conv, s.delta)
	s.ready = false
	return []*mlx.Array{args[0]}, nil
}

func (r *boundRecurrent) invoke(frame *boundFrame, args []*mlx.Array) ([]*mlx.Array, error) {
	o := r.owner
	s := &frame.recurrent[o.index]
	if !s.read || s.ready || len(args) != 6 || args[5] != s.prior {
		return nil, fmt.Errorf("invalid recurrent prior state")
	}
	q := s.query
	if !o.matches(args[0], o.dtype, []int{1, q + o.conv[1], o.conv[2]}) || !o.matches(args[1], o.dtype, []int{1, q, o.conv[2]}) || !o.matches(args[2], o.dtype, []int{1, q, 2 * o.delta[1]}) {
		return nil, fmt.Errorf("recurrent sequence shape/dtype mismatch")
	}
	for _, a := range args[3:5] {
		if a == nil || !slices.Equal(o.ops.dims(a), []int{o.delta[1]}) {
			return nil, fmt.Errorf("recurrent gate shape mismatch")
		}
	}
	for i := 0; i <= len(s.splits); i++ {
		boundary := q
		if i < len(s.splits) {
			boundary = s.splits[i]
		}
		conv := o.ops.slice(args[0], boundary, boundary+o.conv[1])
		if q > 1 {
			conv = o.ops.contiguous(conv)
		}
		s.conv = append(s.conv, conv)
	}
	var y *mlx.Array
	switch {
	case len(s.splits) == 0:
		out, err := r.whole(args[1:], q)
		if err != nil {
			return nil, err
		}
		y = out[0]
		s.delta = append(s.delta, out[1])
	case len(s.splits) == q-1:
		if q > len(r.capture) {
			var err error
			y, err = r.dense(s, args[1:])
			if err != nil {
				return nil, err
			}
			break
		}
		out, err := r.capture[q-1].invoke(args[1:])
		if err != nil {
			return nil, err
		}
		if err := r.result(out, q); err != nil {
			return nil, err
		}
		y = out[0]
		s.delta = append(s.delta, out[2:]...)
		s.delta = append(s.delta, out[1])
	default:
		state, start := args[5], 0
		for i := 0; i <= len(s.splits); i++ {
			end := q
			if i < len(s.splits) {
				end = s.splits[i]
			}
			segment := [5]*mlx.Array{o.ops.slice(args[1], start, end), o.ops.slice(args[2], start, end), args[3], args[4], state}
			out, err := r.whole(segment[:], end-start)
			if err != nil {
				return nil, err
			}
			s.values = append(s.values, out[0])
			state = out[1]
			s.delta = append(s.delta, state)
			start = end
		}
		y = o.ops.concatenate(s.values)
	}
	s.ready = true
	return []*mlx.Array{y}, nil
}

func (r *boundRecurrent) dense(s *boundRecurrentState, args []*mlx.Array) (*mlx.Array, error) {
	prepared, err := r.prepared(args, s.query)
	if err != nil {
		return nil, err
	}
	o := r.owner
	state := args[4]
	var operands [6]*mlx.Array
	for row := range s.query {
		for i, a := range prepared {
			operands[i] = o.ops.slice(a, row, row+1)
		}
		operands[5] = state
		out, err := r.row.invoke(operands[:])
		if err != nil {
			return nil, err
		}
		if !slices.Equal(o.ops.dims(out[0]), []int{1, 1, o.delta[1], o.delta[2]}) || !o.matches(out[1], mlx.DTypeFloat32, o.delta[:]) {
			return nil, fmt.Errorf("recurrent row result shape/dtype mismatch")
		}
		state = out[1]
		s.values = append(s.values, out[0])
		s.delta = append(s.delta, state)
	}
	return o.ops.cast(o.ops.concatenate(s.values), o.dtype), nil
}

func (r *boundRecurrent) result(out []*mlx.Array, query int) error {
	o := r.owner
	if len(out) < 2 || !o.matches(out[0], o.dtype, []int{1, query, o.delta[1], o.delta[2]}) || !o.matches(out[1], mlx.DTypeFloat32, o.delta[:]) {
		return fmt.Errorf("recurrent result shape/dtype mismatch")
	}
	return nil
}

func (r *boundRecurrent) prepared(args []*mlx.Array, query int) ([]*mlx.Array, error) {
	out, err := r.prepare.invoke(args)
	if err != nil {
		return nil, err
	}
	for _, a := range out {
		dims := r.owner.ops.dims(a)
		if len(dims) < 2 || dims[0] != 1 || dims[1] != query {
			return nil, fmt.Errorf("recurrent prepared sequence shape mismatch")
		}
	}
	return out, nil
}

func (r *boundRecurrent) whole(args []*mlx.Array, query int) ([]*mlx.Array, error) {
	var out []*mlx.Array
	var err error
	if query <= len(r.short) {
		out, err = r.short[query-1].invoke(args)
	} else {
		var selected *boundRecurrentCase
		for i := range r.long {
			c := &r.long[i]
			if query >= c.min && query <= c.max {
				if selected != nil {
					return nil, fmt.Errorf("ambiguous recurrent long selection")
				}
				selected = c
			}
		}
		if selected == nil {
			return nil, fmt.Errorf("no recurrent long selection for query %d", query)
		}
		prepared, prepareErr := r.prepared(args, query)
		if prepareErr != nil {
			return nil, prepareErr
		}
		var operands [7]*mlx.Array
		copy(operands[:5], prepared)
		operands[5] = args[4]
		count := 6
		if selected.length {
			operands[6] = r.owner.ops.length(query)
			count = 7
		}
		out, err = selected.call.invoke(operands[:count])
	}
	if err != nil {
		return nil, err
	}
	if err = r.result(out, query); err != nil {
		return nil, err
	}
	return out, nil
}
