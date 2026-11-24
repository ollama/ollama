package graph

import (
	"fmt"
	"os"
	"sync"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
	contract "github.com/ollama/ollama/model/graph"
)

type importedFunction interface {
	Compile() error
	CompileFixed() error
	Call(...*mlx.Array) ([]*mlx.Array, error)
	CallCompiled(...*mlx.Array) ([]*mlx.Array, error)
	Close()
}

func packedLoader(root *model.Root, d contract.Descriptor, importRange func(string, int64, int64) (importedFunction, error)) (func(contract.Function) (importedFunction, error), error) {
	l, err := member(root, d.GraphContainer.File)
	if err != nil {
		return nil, err
	}
	if l.MediaType != "application/vnd.ollama.image.graph" || l.Digest != "sha256:"+d.GraphContainer.SHA256 {
		return nil, fmt.Errorf("invalid graph container member %s", l.Name)
	}
	path, err := manifest.BlobsPath(l.Digest)
	if err != nil {
		return nil, err
	}
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() != l.Size {
		return nil, fmt.Errorf("invalid graph container file: %s", l.Name)
	}
	locations, err := contract.VerifyContainer(path, *d.GraphContainer, d.GraphFiles())
	if err != nil {
		return nil, fmt.Errorf("graph container %s: %w", l.Name, err)
	}
	// Detect replacement or ordinary writes since eager verification. This is
	// an identity check, not protection against hostile concurrent writers.
	recheck := func() error {
		now, err := os.Stat(path)
		if err != nil {
			return fmt.Errorf("graph container changed: %s: %w", l.Name, err)
		}
		if !os.SameFile(info, now) || info.Size() != now.Size() || info.Mode() != now.Mode() || !info.ModTime().Equal(now.ModTime()) {
			return fmt.Errorf("graph container changed: %s", l.Name)
		}
		return nil
	}
	if err := recheck(); err != nil {
		return nil, err
	}
	return func(p contract.Function) (importedFunction, error) {
		location, ok := locations[p.File]
		if !ok || location.SHA256 != p.SHA256 {
			return nil, fmt.Errorf("graph container member differs: %s", p.File)
		}
		if err := recheck(); err != nil {
			return nil, err
		}
		return importRange(location.Path, location.Offset, location.Length)
	}, nil
}

type packedFunctions struct {
	// The model admits one request. Also serialize retained callables with Close.
	mu      sync.Mutex
	closed  bool
	members []*packedFunction
}

type packedFunction struct {
	owner    *packedFunctions
	profile  contract.Function
	policy   string
	load     func(contract.Function) (importedFunction, error)
	function importedFunction
	call     arrayCall
}

func (m *Model) installPackedFunctions(profiles []contract.Function, load func(contract.Function) (importedFunction, error)) error {
	m.packed = &packedFunctions{}
	m.calls = make(map[string]arrayCall, len(profiles))
	for _, p := range profiles {
		policy := "fixed"
		if p.Shapeless {
			policy = "shapeless"
		}
		if usesNativePrograms(m.descriptor.Version) {
			policy = p.Compile
		}
		f := &packedFunction{owner: m.packed, profile: p, policy: policy, load: load}
		m.packed.members = append(m.packed.members, f)
		m.calls[p.File] = f.invoke
	}
	return nil
}

func (f *packedFunction) invoke(inputs ...*mlx.Array) ([]*mlx.Array, error) {
	f.owner.mu.Lock()
	defer f.owner.mu.Unlock()
	if f.owner.closed {
		return nil, fmt.Errorf("graph function %s is closed", f.profile.File)
	}
	if f.call == nil {
		fn, err := f.load(f.profile)
		retained := false
		defer func() {
			if fn != nil && !retained {
				fn.Close()
			}
		}()
		if err != nil {
			return nil, fmt.Errorf("import %s: %w", f.profile.File, err)
		}
		call := fn.CallCompiled
		switch f.policy {
		case "raw":
			call = fn.Call
		case "shapeless":
			err = fn.Compile()
		case "fixed":
			err = fn.CompileFixed()
		default:
			err = fmt.Errorf("invalid compilation policy %q", f.policy)
		}
		if err != nil {
			return nil, fmt.Errorf("compile %s: %w", f.profile.File, err)
		}
		f.function, f.call, retained = fn, call, true
	}
	return f.call(inputs...)
}

func (p *packedFunctions) close() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.closed = true
	for _, f := range p.members {
		if f.function != nil {
			f.function.Close()
		}
		f.function, f.call, f.load = nil, nil, nil
	}
	p.members = nil
}
