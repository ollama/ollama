package graph

import (
	"fmt"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
	contract "github.com/ollama/ollama/model/graph"
)

type recurrentTestArray struct {
	name   string
	shape  []int
	dtype  mlx.DType
	length int
}

type recurrentTestOwner struct {
	cache.Cache
	fixture                   *recurrentTestFixture
	position                  int
	splits                    []int
	conv, delta               *mlx.Array
	writtenConv, writtenDelta []*mlx.Array
	gets, puts                int
}

func (c *recurrentTestOwner) Offset() int { return c.position }
func (c *recurrentTestOwner) Get(_ *batch.Batch, dtype mlx.DType) *nn.RecurrentHistory {
	c.fixture.events = append(c.fixture.events, "get")
	c.gets++
	if dtype != mlx.DTypeBFloat16 {
		c.fixture.t.Fatal("read did not use activation dtype")
	}
	return nn.NewRecurrentHistory(c.conv, c.delta)
}

func (c *recurrentTestOwner) SnapshotSplits(query int) []int {
	c.fixture.events = append(c.fixture.events, "splits")
	if query != c.fixture.query {
		c.fixture.t.Fatal("split query differs")
	}
	return c.splits
}

func (c *recurrentTestOwner) Put(b *batch.Batch, conv, delta []*mlx.Array) {
	c.fixture.events = append(c.fixture.events, "put")
	c.writtenConv, c.writtenDelta = slices.Clone(conv), slices.Clone(delta)
	c.position += int(b.SeqQueryLens[0])
	c.puts++
}

type recurrentTestFixture struct {
	t                                                                *testing.T
	query                                                            int
	events                                                           []string
	arrays                                                           map[*mlx.Array]recurrentTestArray
	owner                                                            *recurrentTestOwner
	profile                                                          contract.Profile
	functions                                                        map[string]arrayCall
	weights                                                          map[string]*mlx.Array
	program                                                          *boundProgram
	hidden, activated, concat, ba, bias, decay, projected, lastState *mlx.Array
	ends                                                             []*mlx.Array
}

func (x *recurrentTestFixture) array(name string, dtype mlx.DType, shape ...int) *mlx.Array {
	a := &mlx.Array{}
	x.arrays[a] = recurrentTestArray{name: name, dtype: dtype, shape: slices.Clone(shape)}
	return a
}

func (x *recurrentTestFixture) ops() recurrentArrayOps {
	return recurrentArrayOps{
		dims:  func(a *mlx.Array) []int { return x.arrays[a].shape },
		dtype: func(a *mlx.Array) mlx.DType { return x.arrays[a].dtype },
		slice: func(a *mlx.Array, start, end int) *mlx.Array {
			m := x.arrays[a]
			if len(m.shape) < 2 || start < 0 || end < start || end > m.shape[1] {
				x.t.Fatalf("invalid slice %s[%d:%d]", m.name, start, end)
			}
			x.events = append(x.events, fmt.Sprintf("slice:%s:%d:%d", m.name, start, end))
			shape := slices.Clone(m.shape)
			shape[1] = end - start
			return x.array(fmt.Sprintf("%s[%d:%d]", m.name, start, end), m.dtype, shape...)
		},
		contiguous: func(a *mlx.Array) *mlx.Array {
			m := x.arrays[a]
			x.events = append(x.events, "contiguous:"+m.name)
			return x.array("copy:"+m.name, m.dtype, m.shape...)
		},
		concatenate: func(as []*mlx.Array) *mlx.Array {
			x.events = append(x.events, fmt.Sprintf("concat:%d", len(as)))
			if len(as) == 0 {
				x.t.Fatal("empty concatenate")
			}
			shape := slices.Clone(x.arrays[as[0]].shape)
			shape[1] = 0
			for _, a := range as {
				shape[1] += x.arrays[a].shape[1]
			}
			return x.array("joined", x.arrays[as[0]].dtype, shape...)
		},
		cast: func(a *mlx.Array, dtype mlx.DType) *mlx.Array {
			x.events = append(x.events, "cast")
			return x.array("cast", dtype, x.arrays[a].shape...)
		},
		length: func(n int) *mlx.Array {
			x.events = append(x.events, fmt.Sprintf("length:%d", n))
			a := x.array("length", mlx.DTypeInt32)
			m := x.arrays[a]
			m.length = n
			x.arrays[a] = m
			return a
		},
	}
}

func newRecurrentTestFixture(t *testing.T, query int, splits []int) *recurrentTestFixture {
	t.Helper()
	recurrentTestNativeState(t)
	x := &recurrentTestFixture{t: t, query: query, arrays: map[*mlx.Array]recurrentTestArray{}, functions: map[string]arrayCall{}}
	x.hidden = x.array("hidden", mlx.DTypeBFloat16, 1, query, 4)
	x.activated = x.array("activated", mlx.DTypeBFloat16, 1, query, 8)
	x.concat = x.array("window", mlx.DTypeBFloat16, 1, query+2, 8)
	x.ba = x.array("ba", mlx.DTypeBFloat16, 1, query, 4)
	x.bias = x.array("bias", mlx.DTypeBFloat16, 2)
	x.decay = x.array("decay", mlx.DTypeFloat32, 2)
	x.projected = x.array("projected", mlx.DTypeBFloat16, 1, query, 4)
	x.owner = &recurrentTestOwner{fixture: x, splits: slices.Clone(splits), conv: x.array("prior-conv", mlx.DTypeBFloat16, 1, 2, 8), delta: x.array("prior-delta", mlx.DTypeFloat32, 1, 2, 2, 2)}
	x.lastState = x.owner.delta
	add := func(name string, inputs, outputs int, call arrayCall) contract.Function {
		x.functions[name] = call
		return contract.Function{File: name, InputCount: inputs, OutputCount: outputs, Compile: "raw"}
	}
	before := add("before", 1, 2, func(in ...*mlx.Array) ([]*mlx.Array, error) {
		x.events = append(x.events, "before")
		if in[0] != x.hidden {
			t.Fatal("before received the wrong hidden handle")
		}
		return []*mlx.Array{x.hidden, x.ba}, nil
	})
	conv := add("conv", 2, 2, func(in ...*mlx.Array) ([]*mlx.Array, error) {
		x.events = append(x.events, "conv")
		if in[0] != x.hidden || in[1] != x.owner.conv {
			t.Fatal("convolution did not consume Get's conv handle")
		}
		return []*mlx.Array{x.activated, x.concat}, nil
	})
	whole := func(label string, n int, capture bool) arrayCall {
		return func(in ...*mlx.Array) ([]*mlx.Array, error) {
			x.events = append(x.events, label)
			if len(in) != 5 || x.arrays[in[0]].shape[1] != n || x.arrays[in[1]].shape[1] != n || in[2] != x.bias || in[3] != x.decay || in[4] != x.lastState {
				t.Fatal("whole segment arguments differ")
			}
			y, end := x.array(label+":y", mlx.DTypeBFloat16, 1, n, 2, 2), x.array(label+":end", mlx.DTypeFloat32, 1, 2, 2, 2)
			out := []*mlx.Array{y, end}
			if capture {
				for i := 1; i < n; i++ {
					a := x.array(fmt.Sprintf("%s:interior:%d", label, i), mlx.DTypeFloat32, 1, 2, 2, 2)
					out = append(out, a)
					x.ends = append(x.ends, a)
				}
			}
			x.lastState = end
			x.ends = append(x.ends, end)
			return out, nil
		}
	}
	r := &contract.Recurrent{Cache: "r"}
	for n := 1; n <= 3; n++ {
		short := add(fmt.Sprintf("short:%d", n), 5, 2, whole(fmt.Sprintf("short:%d", n), n, false))
		r.Short = append(r.Short, short)
		capture := short
		if n > 1 {
			capture = add(fmt.Sprintf("capture:%d", n), 5, n+1, whole(fmt.Sprintf("capture:%d", n), n, true))
		}
		r.Capture = append(r.Capture, capture)
	}
	r.Prepare = add("prepare", 5, 5, func(in ...*mlx.Array) ([]*mlx.Array, error) {
		n := x.arrays[in[0]].shape[1]
		x.events = append(x.events, fmt.Sprintf("prepare:%d", n))
		if in[2] != x.bias || in[3] != x.decay || in[4] != x.lastState || x.arrays[in[1]].shape[1] != n {
			t.Fatal("prepare did not receive segment-local arguments")
		}
		var out []*mlx.Array
		for _, name := range []string{"q", "k", "v", "g", "beta"} {
			out = append(out, x.array(name, mlx.DTypeBFloat16, 1, n, 2, 2))
		}
		return out, nil
	})
	lower := func(name string, length bool) arrayCall {
		return func(in ...*mlx.Array) ([]*mlx.Array, error) {
			n := x.arrays[in[0]].shape[1]
			x.events = append(x.events, fmt.Sprintf("%s:%d", name, n))
			for _, a := range in[:5] {
				if x.arrays[a].shape[1] != n {
					t.Fatal("lower inputs were not sliced together")
				}
			}
			if in[5] != x.lastState {
				t.Fatal("lower call did not carry the previous state")
			}
			if length && (len(in) != 7 || x.arrays[in[6]].length != n || len(x.arrays[in[6]].shape) != 0 || x.arrays[in[6]].dtype != mlx.DTypeInt32) {
				t.Fatal("dynamic length scalar differs")
			}
			if !length && len(in) != 6 {
				t.Fatal("unrequested length operand")
			}
			y, end := x.array(name+":y", mlx.DTypeBFloat16, 1, n, 2, 2), x.array(name+":end", mlx.DTypeFloat32, 1, 2, 2, 2)
			x.lastState = end
			x.ends = append(x.ends, end)
			return []*mlx.Array{y, end}, nil
		}
	}
	r.Row = add("row", 6, 2, lower("row", false))
	r.Long = []contract.RecurrentCase{{Min: 4, Max: 7, Call: add("long", 7, 2, lower("long", true)), Length: true}, {Min: 8, Max: 32, Call: add("fast", 6, 2, lower("fast", false))}}
	after := add("after", 1, 1, func(in ...*mlx.Array) ([]*mlx.Array, error) {
		x.events = append(x.events, "after")
		if !slices.Equal(x.arrays[in[0]].shape, []int{1, query, 2, 2}) || x.arrays[in[0]].dtype != mlx.DTypeBFloat16 {
			t.Fatal("recurrent output geometry/dtype differs")
		}
		return []*mlx.Array{x.projected}, nil
	})
	residual := add("residual", 1, 1, func(in ...*mlx.Array) ([]*mlx.Array, error) {
		x.events = append(x.events, "residual")
		if in[0] != x.projected || x.owner.puts != 1 {
			t.Fatal("residual did not receive published projection handle")
		}
		return in, nil
	})
	x.profile = contract.Profile{QueryLength: query, Inputs: []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "bias"}, {Role: "weight", Name: "decay"}}, Program: &contract.Program{Steps: []contract.Step{
		{Inputs: []int{0}, Call: &before},                                                  // 3:qkv, 4:ba
		{Inputs: []int{3}, Effect: &contract.Effect{Kind: "recurrent_read", Cache: "r"}},   // 5:conv, 6:delta
		{Inputs: []int{3, 5}, Call: &conv},                                                 // 7:activated, 8:concat
		{Inputs: []int{8, 7, 4, 1, 2, 6}, Recurrent: r},                                    // 9:y
		{Inputs: []int{9}, Call: &after},                                                   // 10:projection
		{Inputs: []int{10}, Effect: &contract.Effect{Kind: "recurrent_write", Cache: "r"}}, // 11:identity
		{Inputs: []int{11}, Call: &residual},                                               // 12:residual
	}, Outputs: []int{12}}}
	x.weights = map[string]*mlx.Array{"bias": x.bias, "decay": x.decay}
	return x
}

func (x *recurrentTestFixture) bind() error {
	states := []contract.State{{Tensor: contract.Tensor{Name: "conv", DType: "BF16", Shape: []int{1, 2, 8}}}, {Tensor: contract.Tensor{Name: "delta", DType: "F32", Shape: []int{1, 2, 2, 2}}}}
	m := &Model{descriptor: contract.Descriptor{ContextLength: 32}, calls: x.functions}
	r, err := m.bindNativeRegion([]contract.Profile{x.profile}, states, []contract.Cache{{Name: "r", Kind: "recurrent", Conv: "conv", Recurrent: "delta"}}, x.weights)
	if err != nil {
		return err
	}
	x.program = r.profiles[0].program
	for i := range x.program.steps {
		s := &x.program.steps[i]
		if s.recurrentOwner != nil {
			s.recurrentOwner.ops = x.ops()
		}
		if s.recurrent != nil {
			s.recurrent.owner.ops = x.ops()
		}
	}
	return nil
}

func (x *recurrentTestFixture) call() ([]*mlx.Array, error) {
	b := &batch.Batch{InputIDs: x.hidden, SeqOffsets: []int32{int32(x.owner.position)}, SeqQueryLens: []int32{int32(x.query)}}
	return x.program.call(&boundContext{batch: b, caches: []cache.Cache{x.owner}}, boundInputs{hidden: x.hidden})
}

func recurrentTestNativeState(t *testing.T) {
	t.Helper()
	before, beforeErr := mlx.LoadedLibraryPath()
	t.Cleanup(func() {
		after, afterErr := mlx.LoadedLibraryPath()
		if before != after || (beforeErr == nil) != (afterErr == nil) {
			t.Fatal("CPU test changed native library state")
		}
	})
}
