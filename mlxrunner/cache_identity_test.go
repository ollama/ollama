package mlxrunner

import (
	"debug/macho"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func TestCacheModelSourceManifestListAndLegacy(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name, m := cacheTestModel(t)
	source, err := cacheModelSource(m)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(source.Digests, []string{m.BlobDigest()}) {
		t.Fatalf("source digests = %v, want manifest %s", source.Digests, m.BlobDigest())
	}
	ref, err := manifest.NewManifestReference(m.BlobDigest(), manifest.RunnerMLX, manifest.FormatSafetensors)
	if err != nil {
		t.Fatal(err)
	}
	listName := model.ParseName("cache-list")
	if _, err := manifest.WriteManifestList(listName, []manifest.Manifest{ref}); err != nil {
		t.Fatal(err)
	}
	list, err := manifest.ParseNamedManifestForRunner(listName, manifest.RunnerMLX)
	if err != nil {
		t.Fatal(err)
	}
	listSource, err := cacheModelSource(list)
	if err != nil {
		t.Fatal(err)
	}
	if listSource.Blobs != source.Blobs || !slices.Equal(listSource.Digests, source.Digests) {
		t.Fatalf("manifest list lost selected child association: %v vs %v", listSource, source)
	}
	if _, err := manifest.RemoveNamed(name); err != nil {
		t.Fatal(err)
	}
	blob := filepath.Join(source.Blobs, strings.ReplaceAll(source.Digests[0], ":", "-"))
	if _, err := os.Stat(blob); err != nil {
		t.Fatalf("manifest list lost child blob: %v", err)
	}

	// Inline and legacy manifests can have digests with no physical manifest blob.
	legacy := *m
	legacy.Runner = ""
	data, err := json.Marshal(legacy)
	if err != nil {
		t.Fatal(err)
	}
	legacyName := model.ParseName("cache-legacy")
	if err := manifest.WriteLegacyManifestData(legacyName, data); err != nil {
		t.Fatal(err)
	}
	parsed, err := manifest.ParseNamedManifest(legacyName)
	if err != nil {
		t.Fatal(err)
	}
	legacySource, err := cacheModelSource(parsed)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(legacySource.Digests, []string{m.Config.Digest, m.Layers[0].Digest}) {
		t.Fatalf("legacy source does not use dependency blobs: %v", legacySource.Digests)
	}
	dir := t.TempDir()
	data, err = json.Marshal(legacySource)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, ".model"), data, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := manifest.RemoveNamed(listName); err != nil {
		t.Fatal(err)
	}
	if removedCacheModel(t.Context(), dir) {
		t.Fatal("legacy dependency was removed while its manifest exists")
	}
	if _, err := manifest.RemoveNamed(legacyName); err != nil {
		t.Fatal(err)
	}
	if !removedCacheModel(t.Context(), dir) {
		t.Fatal("final legacy manifest removal retained its dependencies")
	}
}

func TestCacheModelSourceUnavailableStore(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", filepath.Join(t.TempDir(), "missing"))
	source, err := cacheModelSource(&manifest.Manifest{})
	if err == nil || source.Blobs != "" || len(source.Digests) != 0 {
		t.Fatalf("unavailable model source = %+v, %v", source, err)
	}
}

func TestUniversalExecutableBuildID(t *testing.T) {
	data := make([]byte, 16<<10)
	be, le := binary.BigEndian, binary.LittleEndian
	be.PutUint32(data, macho.MagicFat)
	be.PutUint32(data[4:], 2)
	for i, cpu := range []macho.Cpu{macho.CpuAmd64, macho.CpuArm64} {
		offset := uint32((i + 1) * 4096)
		arch := data[8+i*20:]
		be.PutUint32(arch, uint32(cpu))
		be.PutUint32(arch[8:], offset)
		be.PutUint32(arch[12:], 4096)
		be.PutUint32(arch[16:], 12)
		header := data[offset:]
		le.PutUint32(header, macho.Magic64)
		le.PutUint32(header[4:], uint32(cpu))
		copy(header[256:], "\xff Go build ID: \""+[]string{"amd64-build", "arm64-build"}[i]+"\"\n \xff")
	}
	path := filepath.Join(t.TempDir(), "universal")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	id, err := executableBuildID(path)
	if err != nil || id != runtime.GOARCH+"-build" {
		t.Fatalf("universal build ID selected %q: %v", id, err)
	}
}

func TestExecutableBuildID(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	id, err := executableBuildID(exe)
	if err != nil || id == "" {
		t.Fatalf("test executable build ID: %q, %v", id, err)
	}
	path := filepath.Join(t.TempDir(), "runner")
	for _, contents := range []string{
		"", "not a Go binary", `prefix Go build ID: "invented"`,
		"\xff Go build ID: \"\"\n \xff", "\xff Go build ID: \"truncated",
		"\xff Go build ID: \"first-build\"\n \xff",
		"\xff Go build ID: \"second-build\"\n \xff",
	} {
		if err := os.WriteFile(path, []byte(contents), 0o600); err != nil {
			t.Fatal(err)
		}
		got, err := executableBuildID(path)
		if strings.Contains(contents, "-build") {
			if err != nil || !strings.Contains(contents, got) || got == "" {
				t.Fatalf("valid embedded stamp: %q, %v", got, err)
			}
		} else if err == nil || got != "" {
			t.Fatalf("accepted missing or damaged build ID: %q, %v", got, err)
		}
	}
}
