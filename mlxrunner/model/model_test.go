package model_test

import (
	"errors"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlxrunner/model"
	_ "github.com/ollama/ollama/mlxrunner/model/architectures"
)

func TestDeclaredGraphDoesNotUseLegacyConstructor(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	called := false
	sentinel := errors.New("legacy constructor reached")
	model.Register("GraphAdmissionSentinel", func(*model.Root) (model.Model, error) {
		called = true
		return nil, sentinel
	})
	layer := func(name, data string) manifest.Layer {
		t.Helper()
		l, err := manifest.NewLayer(strings.NewReader(data), manifest.MediaTypeImageJSON)
		if err != nil {
			t.Fatal(err)
		}
		l.Name = name
		return l
	}
	config := layer("config.json", `{"architectures":["GraphAdmissionSentinel"]}`)
	root := &model.Root{Manifest: &manifest.Manifest{Layers: []manifest.Layer{config}}}
	if _, err := model.New(root); !errors.Is(err, sentinel) || !called {
		t.Fatalf("legacy path changed: called=%t err=%v", called, err)
	}
	called = false
	root.Manifest.Layers = append(root.Manifest.Layers, layer("graph.json", `{"version":0}`))
	_, err := model.New(root)
	if called || err == nil || !strings.Contains(err.Error(), "graph descriptor") {
		t.Fatalf("declared graph fell through: legacy=%t err=%v", called, err)
	}
}
