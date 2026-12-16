//go:build harmonyos

package main

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestExecutableRuntimeLayoutUnchanged(t *testing.T) {
	paths, err := harmonyRuntimeLayout("/example/bin/ollama-app")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{"ollama-app": "/example/bin/ollama-app", "ollama": "/example/bin/ollama", "llama-server": "/example/lib/ollama/llama-server",
		"pico-service-launcher": "/example/bin/pico-service-launcher", "pico-storage-probe": "/example/bin/pico-storage-probe"}
	if paths.BinRoot != "/example/bin" || paths.Server != want["llama-server"] || !reflect.DeepEqual(paths.Components, want) {
		t.Fatal(paths)
	}
	ctx, cancel := harmonyAppContext(context.Background())
	if ctx.Err() != nil {
		t.Fatal(ctx.Err())
	}
	cancel()
	if ctx.Err() != context.Canceled {
		t.Fatal("default lifetime cancellation lost")
	}
}

func TestX90RuntimeComponents(t *testing.T) {
	root := t.TempDir()
	exe := filepath.Join(root, "bin", "ollama-app")
	lib := filepath.Join(root, "lib")
	runners := filepath.Join(lib, "ollama")
	if err := os.MkdirAll(runners, 0700); err != nil {
		t.Fatal(err)
	}
	plugin := filepath.Join(lib, "libllama-kirin-npu.so")
	short := filepath.Join(runners, "ollama-qwen4-x90")
	for i, path := range []string{plugin, short, short + "-long"} {
		if err := os.WriteFile(path, []byte("fixture"), 0700); err != nil {
			t.Fatal(err)
		}
		layout, err := harmonyRuntimeLayout(exe)
		if i == 1 {
			if err == nil {
				t.Fatal("accepted incomplete worker pair")
			}
			continue
		}
		if err != nil || layout.Components[filepath.Base(path)] != path || len(layout.Components) != 6+i {
			t.Fatal(layout, err)
		}
	}
}
