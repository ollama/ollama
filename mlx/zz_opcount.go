package mlx

// #include "generated.h"
import "C"

// PROBE: counts arrays created between OpCountStart and OpCountReport by
// op name and the first caller outside this package.

import (
	"fmt"
	"unsafe"
	"runtime"
	"sort"
	"strings"
)

var opCounting, opCloning bool
var opCounts map[string]int

func OpCountStart() {
	opCounting = true
	opCounts = map[string]int{}
}

func opCount(name string) {
	pcs := make([]uintptr, 16)
	n := runtime.Callers(3, pcs)
	frames := runtime.CallersFrames(pcs[:n])
	site := "?"
	for {
		f, more := frames.Next()
		if !strings.HasPrefix(f.Function, "github.com/ollama/ollama/mlx.") {
			fn := f.Function[strings.LastIndex(f.Function, "/")+1:]
			site = fmt.Sprintf("%s:%d", fn, f.Line)
			break
		}
		if !more {
			break
		}
	}
	if opCloning {
		name = "CLONE(" + name + ")"
		opCloning = false
	}
	opCounts[name+" @ "+site]++
}

func OpCountReport() string {
	opCounting = false
	type kv struct {
		k string
		v int
	}
	var all []kv
	total := 0
	byName := map[string]int{}
	for k, v := range opCounts {
		all = append(all, kv{k, v})
		total += v
		byName[k[:strings.Index(k, " @ ")]] += v
	}
	sort.Slice(all, func(i, j int) bool { return all[i].v > all[j].v })
	var b strings.Builder
	fmt.Fprintf(&b, "opcount total %d\n", total)
	var names []kv
	for k, v := range byName {
		names = append(names, kv{k, v})
	}
	sort.Slice(names, func(i, j int) bool { return names[i].v > names[j].v })
	for _, e := range names {
		fmt.Fprintf(&b, "  name %6d %s\n", e.v, e.k)
	}
	for i, e := range all {
		if i >= 120 {
			break
		}
		fmt.Fprintf(&b, "  site %6d %s\n", e.v, e.k)
	}
	return b.String()
}

// ZZPtr returns the data pointer of an evaluated array (PROBE).
func (t *Array) ZZPtr() uintptr {
	var ok C.bool
	C._mlx_array_is_available(&ok, t.ctx)
	if !ok {
		return 0
	}
	return uintptr(unsafe.Pointer(C.mlx_array_data_uint8(t.ctx)))
}

type zzInput struct {
	kernel, name, site string
	a                  *Array
}

var zzInputs []zzInput
var zzInputScope *Scope

func zzRecordInputs(kernel string, names []string, inputs []*Array) {
	if zzInputScope == nil {
		zzInputScope = NewScope()
	}
	pcs := make([]uintptr, 16)
	n := runtime.Callers(3, pcs)
	frames := runtime.CallersFrames(pcs[:n])
	site := "?"
	for {
		f, more := frames.Next()
		if !strings.HasPrefix(f.Function, "github.com/ollama/ollama/mlx.") {
			fn := f.Function[strings.LastIndex(f.Function, "/")+1:]
			site = fmt.Sprintf("%s:%d", fn, f.Line)
			break
		}
		if !more {
			break
		}
	}
	for i, in := range inputs {
		if in == nil {
			continue
		}
		c := in.Clone()
		zzInputScope.Attach(c)
		name := ""
		if i < len(names) {
			name = names[i]
		}
		zzInputs = append(zzInputs, zzInput{kernel, name, site, c})
	}
}

// ZZInputReport lists the non-row-contiguous inputs of non-strided kernels
// recorded since OpCountStart, which MLX copies before the launch.
func ZZInputReport() string {
	counts := map[string]int{}
	unknown := 0
	for _, in := range zzInputs {
		var avail C.bool
		C._mlx_array_is_available(&avail, in.a.ctx)
		if !avail {
			unknown++
			continue
		}
		var rc C.bool
		C._mlx_array_is_row_contiguous(&rc, in.a.ctx)
		if !rc {
			nd := len(in.a.Dims())
			st := unsafe.Slice(C.mlx_array_strides(in.a.ctx), nd)
			strides := make([]int, nd)
			for i := range strides {
				strides[i] = int(st[i])
			}
			counts[fmt.Sprintf("%s.%s @ %s %v strides %v", in.kernel, in.name, in.site, in.a.Dims(), strides)]++
		}
	}
	type kv struct {
		k string
		v int
	}
	var all []kv
	total := 0
	for k, v := range counts {
		all = append(all, kv{k, v})
		total += v
	}
	sort.Slice(all, func(i, j int) bool { return all[i].v > all[j].v })
	var b strings.Builder
	fmt.Fprintf(&b, "noncontig inputs %d of %d (unevaluated %d)\n", total, len(zzInputs), unknown)
	for _, e := range all {
		fmt.Fprintf(&b, "  nc %5d %s\n", e.v, e.k)
	}
	zzInputs = nil
	if zzInputScope != nil {
		zzInputScope.Close()
		zzInputScope = nil
	}
	return b.String()
}
