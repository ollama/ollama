package mlx

import "math"

// scalarKey identifies a cached scalar by dtype and bit pattern.
type scalarKey struct {
	dtype DType
	bits  uint64
}

// scalarCacheLimit bounds the cached scalars. Kernel launches pass history
// lengths, which change every step, so the cache restarts when full.
const scalarCacheLimit = 4096

var (
	scalarScope  *Scope
	scalarArrays map[scalarKey]*Array
)

// Scalar returns a shared scalar array holding v. A graph that reads the
// same small constant at every layer then binds one evaluated array rather
// than creating and uploading a new one per use. The result must not be
// modified or attached to another scope. Like other MLX state, the cache is
// used only on the MLX thread.
func Scalar[T int | int32 | float32](v T) *Array {
	var key scalarKey
	switch x := any(v).(type) {
	case int:
		key = scalarKey{DTypeInt32, uint64(uint32(int32(x)))}
		if int(int32(x)) != x {
			return FromValue(x)
		}
	case int32:
		key = scalarKey{DTypeInt32, uint64(uint32(x))}
	case float32:
		key = scalarKey{DTypeFloat32, uint64(math.Float32bits(x))}
	}
	if a, ok := scalarArrays[key]; ok && a.valid() {
		return a
	}
	if scalarScope == nil || len(scalarArrays) >= scalarCacheLimit {
		// Graphs that still read a dropped scalar hold their own reference.
		if scalarScope != nil {
			scalarScope.Close()
		}
		scalarScope = NewScope()
		scalarArrays = make(map[scalarKey]*Array)
	}
	var a *Array
	switch x := any(v).(type) {
	case int:
		a = FromValue(int(int32(x)))
	case int32:
		a = FromValue(int(x))
	case float32:
		a = FromValue(x)
	}
	scalarScope.Attach(a)
	scalarArrays[key] = a
	return a
}
