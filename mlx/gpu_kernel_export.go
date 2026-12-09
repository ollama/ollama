package mlx

// The exported kernel-authoring API. gpu_kernel.go owns the implementation;
// this thin layer lets model packages define their own custom GPU kernels
// without any kernel internals living outside mlx.

// KernelSource is one backend's implementation of a kernel.
type KernelSource struct {
	Source string
	Header string
}

// KernelSpec describes a custom kernel. Metal and CUDA are both optional; a
// backend that cannot be created or launched disables itself permanently.
type KernelSpec struct {
	Name    string
	Inputs  []string
	Outputs []string
	Metal   KernelSource
	CUDA    KernelSource
	// Strided allows kernels to index input views using <name>_shape and
	// <name>_strides without requiring a row-contiguous copy.
	Strided bool
	// AtomicOutputs binds every Metal output as device atomic<T>, for kernels
	// that accumulate across threadgroups; pair it with
	// KernelLaunch.ZeroOutputs. CUDA kernels declare their own atomics.
	AtomicOutputs bool
	// Fallback computes the same outputs with graph ops when no GPU backend
	// can run the launch. Kernels whose callers decline gracefully through
	// ApplyMetal or ApplyCUDA leave it nil.
	Fallback func(KernelLaunch) []*Array
}

// KernelDTypeArg names a dtype template argument for one launch.
type KernelDTypeArg struct {
	Name  string
	DType DType
}

// KernelIntArg names an int template argument for one launch.
type KernelIntArg struct {
	Name  string
	Value int
}

// KernelOutput declares one kernel output buffer.
type KernelOutput struct {
	Name  string
	Shape []int32
	DType DType
}

// KernelLaunch is the per-call configuration shared by Kernel.Run,
// Kernel.ApplyMetal, and Kernel.ApplyCUDA.
type KernelLaunch struct {
	DTypes      []KernelDTypeArg
	Ints        []KernelIntArg
	Outputs     []KernelOutput
	Grid        [3]int
	ThreadGroup [3]int
	Inputs      []*Array
	// ZeroOutputs fills every output with zero before the launch, for kernels
	// that accumulate into their outputs.
	ZeroOutputs bool
}

func (l KernelLaunch) internal() gpuLaunch {
	return gpuLaunch{
		dtypes:      l.DTypes,
		ints:        l.Ints,
		outputs:     l.Outputs,
		grid:        l.Grid,
		threadGroup: l.ThreadGroup,
		inputs:      l.Inputs,
		zeroOutputs: l.ZeroOutputs,
	}
}

func kernelLaunchFrom(l gpuLaunch) KernelLaunch {
	return KernelLaunch{
		DTypes:      l.dtypes,
		Ints:        l.ints,
		Outputs:     l.outputs,
		Grid:        l.grid,
		ThreadGroup: l.threadGroup,
		Inputs:      l.inputs,
		ZeroOutputs: l.zeroOutputs,
	}
}

// Kernel is a custom GPU kernel defined outside the mlx package.
type Kernel struct {
	spec KernelSpec
	k    gpuKernel
}

// Spec returns the spec the kernel was built from, for deriving variants and
// for diagnostics. Its slices are shared with the kernel: do not modify them.
func (k *Kernel) Spec() KernelSpec {
	return k.spec
}

// NewKernel wraps a kernel spec. Each backend compiles on first launch. The
// kernel keeps spec's slices: do not modify them afterwards.
func NewKernel(spec KernelSpec) *Kernel {
	var fallback func(gpuLaunch) []*Array
	if spec.Fallback != nil {
		fallback = func(launch gpuLaunch) []*Array {
			return spec.Fallback(kernelLaunchFrom(launch))
		}
	}
	return &Kernel{spec: spec, k: gpuKernel{
		name:          spec.Name,
		inputs:        spec.Inputs,
		outputs:       spec.Outputs,
		metal:         gpuSource{source: spec.Metal.Source, header: spec.Metal.Header},
		cuda:          gpuSource{source: spec.CUDA.Source, header: spec.CUDA.Header},
		strided:       spec.Strided,
		atomicOutputs: spec.AtomicOutputs,
		fallback:      fallback,
	}}
}

// Run executes the kernel with the first backend that works, in CUDA, Metal,
// fallback order. It panics if no variant can run the launch.
func (k *Kernel) Run(launch KernelLaunch) []*Array {
	return k.k.run(launch.internal())
}

// ApplyMetal launches the Metal backend only, reporting whether it ran.
func (k *Kernel) ApplyMetal(launch KernelLaunch) ([]*Array, bool) {
	return k.k.applyMetal(launch.internal())
}

// ApplyCUDA builds a CUDA-only launch and reports whether CUDA accepted it.
// The returned arrays remain lazy until evaluated.
func (k *Kernel) ApplyCUDA(launch KernelLaunch) ([]*Array, bool) {
	return k.k.applyCUDA(launch.internal())
}

// KernelArchitecture returns the default device's architecture, the string
// MLX tunes its native kernels on, such as "applegpu_g17s"; see AppleGPU. It
// is empty when the device reports none.
func KernelArchitecture() string {
	return kernelArchitecture()
}

// AppleGPU returns the two device facts MLX's Metal backend tunes on, read
// from an architecture such as "applegpu_g17s": the generation (M2 14 through
// M5 17) and the size class ('g' or 'p' base, 's' Pro and Max, 'd' Ultra).
// Other devices return zeros.
func AppleGPU(architecture string) (generation int, size byte) {
	return appleGPU(architecture)
}

// HasMetalTensorOps reports whether Metal 4 tensor ops can be JIT'd on this
// device and runtime (macOS 26 or later on Apple GPUs).
func HasMetalTensorOps() bool {
	return hasMetalTensorOps()
}
