package mlx

// #include "generated.h"
import "C"

import (
	"fmt"
	"os"
	"strings"
)

// Local profiling helper (not for upstream): records custom kernel launches
// and can replay them for GPU-time attribution.

var (
	KTraceOn    bool
	KTraceNames []string

	// KCaptureOn records every custom Metal launch so ReplayKernels can
	// launch it again on the same (materialized) inputs.
	KCaptureOn bool
	KCaptured  []KLaunch
)

type KLaunch struct {
	k *gpuKernel
	l gpuLaunch
}

func (c KLaunch) Name() string { return c.k.name }

func ktrace(name string) {
	if KTraceOn {
		KTraceNames = append(KTraceNames, name)
	}
}

func kcapture(k *gpuKernel, l gpuLaunch) {
	if KCaptureOn {
		// Hold unscoped references: caches free their previous state.
		ins := make([]*Array, len(l.inputs))
		for i, in := range l.inputs {
			t := &Array{name: in.name}
			mlxCheck(C.mlx_array_set(&t.ctx, in.ctx))
			ins[i] = t
		}
		l.inputs = ins
		KCaptured = append(KCaptured, KLaunch{k, l})
	}
}

// ReplayKernels launches the captured kernels whose index keep accepts and
// returns their outputs (not evaluated).
func ReplayKernels(keep func(i int, name string) bool) []*Array {
	on := KCaptureOn
	KCaptureOn = false
	defer func() { KCaptureOn = on }()
	var outs []*Array
	for i, c := range KCaptured {
		if keep(i, c.k.name) {
			outs = append(outs, c.k.run(c.l)...)
		}
	}
	return outs
}

func (c KLaunch) Input(i int) *Array { return c.l.inputs[i] }

var chainKernels = map[string]*gpuKernel{}

// ReplayKernelsChained is ReplayKernels with each kept launch made to wait
// for the previous one through an unread input, so launches run one after
// another as a forward's dependent chain does.
func ReplayKernelsChained(keep func(i int, name string) bool) []*Array {
	on := KCaptureOn
	KCaptureOn = false
	defer func() { KCaptureOn = on }()
	var outs []*Array
	var prev *Array
	for i, c := range KCaptured {
		if !keep(i, c.k.name) {
			continue
		}
		k, l := c.k, c.l
		if prev != nil {
			ck, ok := chainKernels[k.name]
			if !ok {
				ck = &gpuKernel{name: k.name + "_chain", inputs: append(append([]string(nil), k.inputs...), "zzdep"),
					outputs: k.outputs, metal: k.metal, strided: k.strided, atomicOutputs: k.atomicOutputs}
				chainKernels[k.name] = ck
			}
			k = ck
			l.inputs = append(append([]*Array(nil), l.inputs...), prev)
		}
		o := k.run(l)
		prev = o[0]
		outs = append(outs, o...)
	}
	return outs
}

// Describe lists the launch's inputs as name:dims:dtype.
func (c KLaunch) Describe() string {
	s := ""
	for i, in := range c.l.inputs {
		name := ""
		if i < len(c.k.inputs) {
			name = c.k.inputs[i]
		}
		s += fmt.Sprintf(" %s%v:%v", name, in.Dims(), in.DType())
	}
	return s
}

// kfake (INK_FAKEKERNELS=name,...) returns cached zero outputs instead of
// launching the named kernels: a timing upper bound only, never correct.
var (
	kfakeNames = func() map[string]bool {
		m := map[string]bool{}
		for _, n := range strings.Split(os.Getenv("INK_FAKEKERNELS"), ",") {
			if n != "" {
				m[n] = true
			}
		}
		return m
	}()
	kfakeScope = NewScope()
)

func kfake(name string, l gpuLaunch) ([]*Array, bool) {
	if !kfakeNames[name] || kfakeBusy {
		return nil, false
	}
	key := name
	for _, o := range l.outputs {
		key += fmt.Sprint(o.Shape, o.DType)
	}
	if outs, ok := kfakeReal[key]; ok {
		cl := make([]*Array, len(outs))
		for i, a := range outs {
			cl[i] = a.Clone()
		}
		return cl, true
	}
	// First launch of this shape: run it for real and keep its outputs, so
	// later launches reuse realistic values (routing stays varied).
	kfakeBusy = true
	outs, ok := kfakeKernel[name].applyMetal(l)
	kfakeBusy = false
	if !ok {
		return nil, false
	}
	keep := make([]*Array, len(outs))
	for i, a := range outs {
		keep[i] = a.Clone()
		kfakeScope.Attach(keep[i])
	}
	Eval(keep...)
	kfakeReal[key] = keep
	return outs, true
}

var (
	kfakeBusy   bool
	kfakeReal   = map[string][]*Array{}
	kfakeKernel = map[string]*gpuKernel{}
)
