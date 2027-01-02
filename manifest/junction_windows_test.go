package manifest

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/types/model"
)

func TestManifestsWithModelsJunction(t *testing.T) {
	for _, tt := range []struct{ name, model string }{
		{"short", "example"},
		{"long", strings.Repeat("n", 80) + "/" + strings.Repeat("m", 80)},
	} {
		t.Run(tt.name, func(t *testing.T) {
			store := t.TempDir()
			link := filepath.Join(t.TempDir(), ".ollama")
			// Junction targets may spell the drive letter in either case.
			target := strings.ToLower(store[:1]) + store[1:]
			if output, err := exec.Command("cmd", "/c", "mklink", "/J", link, target).CombinedOutput(); err != nil {
				t.Fatalf("create junction: %v\n%s", err, output)
			}
			t.Cleanup(func() {
				if err := os.Remove(link); err != nil {
					t.Error(err)
				}
			})
			t.Setenv("OLLAMA_MODELS", filepath.Join(link, "models"))

			name := model.ParseName(tt.model)
			createManifest(t, filepath.Join(store, "models"), name.Filepath())
			if _, err := ParseNamedManifest(name); err != nil {
				t.Fatal(err)
			}
			manifests, err := Manifests(false)
			if err != nil {
				t.Fatal(err)
			}
			if _, ok := manifests[model.ParseNameFromFilepath(name.Filepath())]; !ok {
				t.Fatalf("model %s missing from %v", name, manifests)
			}
			if err := WriteManifest(name, Layer{}, nil); err != nil {
				t.Fatal(err)
			}
			if _, err := ParseNamedManifest(name); err != nil {
				t.Fatal(err)
			}
		})
	}
}
