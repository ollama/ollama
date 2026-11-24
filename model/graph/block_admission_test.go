package graph

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// This is metadata/file-integrity coverage, not native archive execution.
func TestBlockCompleteMemberAdmission(t *testing.T) {
	d := blockAttentionFixture(t)
	dir, base := writeFixture(t)
	d.Assets = base.Assets
	write := func(name string, data []byte) string {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o600); err != nil {
			t.Fatal(err)
		}
		return fmt.Sprintf("%x", sha256.Sum256(data))
	}
	d.Assets = append(d.Assets, File{File: d.Draft.Block.Config, SHA256: write(d.Draft.Block.Config, []byte(`{}`))})
	digests := map[string]string{}
	for _, f := range d.GraphFiles() {
		digests[f.File] = write(f.File, []byte("CPU-only metadata fixture: "+f.File))
	}
	data, err := json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	var tree any
	if err := json.Unmarshal(data, &tree); err != nil {
		t.Fatal(err)
	}
	var stamp func(any)
	stamp = func(value any) {
		switch v := value.(type) {
		case map[string]any:
			if file, ok := v["file"].(string); ok && digests[file] != "" {
				v["sha256"] = digests[file]
			}
			for _, child := range v {
				stamp(child)
			}
		case []any:
			for _, child := range v {
				stamp(child)
			}
		}
	}
	stamp(tree)
	data, err = json.Marshal(tree)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Read(bytes.NewReader(data), testHash); err != nil {
		t.Fatal(err)
	}
	write("graph.json", data)
	a, err := Admit(dir, testHash)
	if err != nil {
		t.Fatal(err)
	}
	if len(a.GraphPaths) != len(digests) || len(a.WeightPaths) != 1 {
		t.Fatalf("incomplete admission: %v", a.GraphPaths)
	}
	for _, name := range []string{"block-0-1.mlxfn", "before-3.mlxfn", "after-3.mlxfn", "block-head.mlxfn", "attention-array.mlxfn", "draft-config.json"} {
		saved, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		write(name, []byte("corrupt"))
		if _, err := Admit(dir, testHash); err == nil || !strings.Contains(err.Error(), "digest mismatch for "+name) {
			t.Fatalf("unvalidated %s: %v", name, err)
		}
		if err := a.Recheck(); err == nil || !strings.Contains(err.Error(), name) {
			t.Fatalf("untracked %s: %v", name, err)
		}
		write(name, saved)
		a, err = Admit(dir, testHash)
		if err != nil {
			t.Fatal(err)
		}
	}
}
