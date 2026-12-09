package mlx

import "math"

// scalarKey identifies a cached scalar by dtype and bit pattern.
type scalarKey struct {
	dtype DType
	bits  uint64
}

// scalarGeneration is one generation of cached scalars and the scope that
// holds them.
type scalarGeneration struct {
	scope  *Scope
	arrays map[scalarKey]*Array
}

// scalarGenerationLimit bounds each generation. Kernel launches pass history
// lengths, which change every step, so a full generation retires the older
// one; a scalar looked up again since then carries over.
const scalarGenerationLimit = 2048

var scalarCurrent, scalarPrevious scalarGeneration

// Scalar returns a shared scalar array holding v. A graph that reads the
// same small constant at every layer then binds one existing array rather
// than creating a new one per use. Use the result as an input to the graph
// being built: do not modify it, attach it to another scope or keep the
// handle, since the cache frees retired generations. Like other MLX state,
// the cache is used only on the MLX thread.
func Scalar[T int | int32 | float32](v T) *Array {
	var key scalarKey
	switch x := any(v).(type) {
	case int:
		if int(int32(x)) != x {
			return FromValue(x)
		}
		return Scalar(int32(x))
	case int32:
		key = scalarKey{DTypeInt32, uint64(uint32(x))}
	case float32:
		key = scalarKey{DTypeFloat32, uint64(math.Float32bits(x))}
	}
	if a, ok := scalarCurrent.arrays[key]; ok && a.valid() {
		return a
	}
	if len(scalarCurrent.arrays) >= scalarGenerationLimit {
		// Graphs that still read a retired scalar hold their own reference.
		scalarPrevious.scope.Close()
		scalarPrevious, scalarCurrent = scalarCurrent, scalarGeneration{}
	}
	if scalarCurrent.arrays == nil {
		scalarCurrent = scalarGeneration{scope: NewScope(), arrays: make(map[scalarKey]*Array)}
	}
	var a *Array
	if old, ok := scalarPrevious.arrays[key]; ok && old.valid() {
		// Keep a scalar still in use: move it to the current generation.
		delete(scalarPrevious.arrays, key)
		scalarPrevious.scope.Detach(old)
		a = old
	} else {
		switch x := any(v).(type) {
		case int32:
			a = FromValue(int(x))
		case float32:
			a = FromValue(x)
		}
	}
	scalarCurrent.scope.Attach(a)
	scalarCurrent.arrays[key] = a
	return a
}
