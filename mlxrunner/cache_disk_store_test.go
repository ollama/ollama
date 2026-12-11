package mlxrunner

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func cacheTestNamespace(model string) string {
	return fmt.Sprintf("%064x-%x", 0, sha256.Sum256([]byte(model)))
}

func cacheTestModel(t *testing.T) (model.Name, *manifest.Manifest) {
	t.Helper()
	config, err := manifest.NewLayer(strings.NewReader("{\"model_format\":\"safetensors\"}"), manifest.MediaTypeImageConfig)
	if err != nil {
		t.Fatal(err)
	}
	weights, err := manifest.NewLayer(strings.NewReader("model weights"), manifest.MediaTypeImageTensor)
	if err != nil {
		t.Fatal(err)
	}
	name := model.ParseName("cache-model")
	if err := manifest.WriteManifestWithMetadata(name, config, []manifest.Layer{weights}, manifest.RunnerMLX, manifest.FormatSafetensors); err != nil {
		t.Fatal(err)
	}
	m, err := manifest.ParseNamedManifestForRunner(name, manifest.RunnerMLX)
	if err != nil {
		t.Fatal(err)
	}
	return name, m
}

func TestCacheDiskStoreModelRemovalWaitsForAliasesAndWriters(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	root := t.TempDir()
	t.Setenv("OLLAMA_KV_CACHE_DIR", root)
	t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", "100MiB")
	t.Setenv("OLLAMA_KV_CACHE_DISK_TTL", "24h")
	name, m := cacheTestModel(t)
	data, err := manifest.ReadManifestData(name)
	if err != nil {
		t.Fatal(err)
	}
	alias := model.ParseName("cache-alias")
	if err := manifest.WriteManifestData(alias, data); err != nil {
		t.Fatal(err)
	}
	source, err := cacheModelSource(m)
	if err != nil {
		t.Fatal(err)
	}
	s, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("deleted"), 100<<20, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.close)
	if err := s.recordSource(t.Context(), source); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(s.dir, "recent.kv")
	if err := os.WriteFile(path, []byte("checkpoint"), 0o600); err != nil {
		t.Fatal(err)
	}
	s.close()
	if _, err := manifest.RemoveNamed(name); err != nil {
		t.Fatal(err)
	}
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("remaining alias lost checkpoint: %v", err)
	}
	s, err = openCacheDiskStore(t.Context(), root, cacheTestNamespace("deleted"), 100<<20, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.close)
	peer, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("deleted"), 100<<20, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(peer.close)
	if _, err := manifest.RemoveNamed(alias); err != nil {
		t.Fatal(err)
	}
	s.close()
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("live peer lost checkpoint: %v", err)
	}
	// An already loaded model may finish a request after its final alias is removed.
	pending := filepath.Join(peer.dir, ".pending-final")
	reservation, err := peer.reserveWrite(t.Context(), pending, 10)
	if err != nil {
		t.Fatal(err)
	}
	late := filepath.Join(peer.dir, "late.kv")
	if err := os.WriteFile(late, []byte("late write"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := reservation.Close(); err != nil {
		t.Fatal(err)
	}
	peer.close()
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{path, late} {
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("removed model retained checkpoint %q: %v", path, err)
		}
	}
}

func TestCacheDiskStoreModelRemovalWithSharedTensors(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	root := t.TempDir()
	t.Setenv("OLLAMA_KV_CACHE_DIR", root)
	t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", "100MiB")
	t.Setenv("OLLAMA_KV_CACHE_DISK_TTL", "24h")
	name, m := cacheTestModel(t)
	data, err := manifest.ReadManifestData(name)
	if err != nil {
		t.Fatal(err)
	}
	// A different manifest retains every dependency, including the config blob.
	if err := manifest.WriteManifestData(model.ParseName("other-model"), append(data, '\n')); err != nil {
		t.Fatal(err)
	}
	source, err := cacheModelSource(m)
	if err != nil {
		t.Fatal(err)
	}
	s, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("shared-tensors"), 100<<20, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.close)
	if err := s.recordSource(t.Context(), source); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(s.dir, "recent.kv")
	if err := os.WriteFile(path, []byte("checkpoint"), 0o600); err != nil {
		t.Fatal(err)
	}
	s.close()
	removed, err := manifest.RemoveNamed(name)
	if err != nil {
		t.Fatal(err)
	}
	if len(removed) != 1 || removed[0] != m.BlobDigest() {
		t.Fatalf("removed %v, want only manifest %q", removed, m.BlobDigest())
	}
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("unreferenced manifest retained checkpoint: %v", err)
	}
}

func TestCacheDiskStoreModelRemovalAcrossStores(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_KV_CACHE_DIR", root)
	t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", "100MiB")
	t.Setenv("OLLAMA_KV_CACHE_DISK_TTL", "24h")
	modelDirs := []string{t.TempDir(), t.TempDir()}
	var sources []cacheSource
	var paths []string
	for _, dir := range modelDirs {
		t.Setenv("OLLAMA_MODELS", dir)
		_, m := cacheTestModel(t)
		source, err := cacheModelSource(m)
		if err != nil {
			t.Fatal(err)
		}
		sources = append(sources, source)
		s, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace(source.Blobs), 100<<20, checkpointDiskTTL)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(s.close)
		if err := s.recordSource(t.Context(), source); err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(s.dir, "recent.kv")
		if err := os.WriteFile(path, []byte("checkpoint"), 0o600); err != nil {
			t.Fatal(err)
		}
		paths = append(paths, path)
		s.close()
	}
	if sources[0].Blobs == sources[1].Blobs || sources[0].Digests[0] != sources[1].Digests[0] {
		t.Fatalf("sources do not isolate identical models: %v", sources)
	}
	t.Setenv("OLLAMA_MODELS", modelDirs[0])
	if _, err := manifest.RemoveNamed(model.ParseName("cache-model")); err != nil {
		t.Fatal(err)
	}
	t.Setenv("OLLAMA_MODELS", modelDirs[1])
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(paths[0]); !os.IsNotExist(err) {
		t.Fatalf("removed store retained checkpoint: %v", err)
	}
	if _, err := os.Stat(paths[1]); err != nil {
		t.Fatalf("other model store lost checkpoint: %v", err)
	}
}

func TestCacheDiskStoreSourcePublication(t *testing.T) {
	s, err := openCacheDiskStore(t.Context(), t.TempDir(), cacheTestNamespace("source"), 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer s.close()
	outside := filepath.Join(t.TempDir(), "unrelated")
	if err := os.WriteFile(outside, []byte("keep"), 0o600); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(s.dir, ".model")
	if err := os.Symlink(outside, path); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	source := cacheSource{Blobs: t.TempDir(), Digests: []string{"sha256:" + strings.Repeat("a", 64)}}
	if err := s.recordSource(t.Context(), source); err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(outside); err != nil || string(data) != "keep" {
		t.Fatalf("changed symlink target: data=%q, error=%v", data, err)
	}
	if info, err := os.Lstat(path); err != nil || !info.Mode().IsRegular() {
		t.Fatalf("published metadata is not a regular file: %v", err)
	}
	if !removedCacheModel(t.Context(), s.dir) {
		t.Fatal("published metadata did not identify missing model")
	}
}

func TestRemovedCacheModelConservativeMetadata(t *testing.T) {
	for _, condition := range []string{"removed", "missing metadata", "corrupt metadata", "symlink metadata", "directory metadata", "invalid digest", "unavailable store", "canceled"} {
		t.Run(condition, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			name, m := cacheTestModel(t)
			source, err := cacheModelSource(m)
			if err != nil {
				t.Fatal(err)
			}
			dir := t.TempDir()
			if condition == "invalid digest" {
				source.Digests = append(source.Digests, "../outside")
			}
			data, err := json.Marshal(source)
			if err != nil {
				t.Fatal(err)
			}
			if condition == "corrupt metadata" {
				data = []byte("{")
			}
			if condition != "missing metadata" {
				path := filepath.Join(dir, ".model")
				if condition == "symlink metadata" {
					path = filepath.Join(t.TempDir(), "source")
					if err := os.Symlink(path, filepath.Join(dir, ".model")); err != nil {
						t.Skipf("symlinks unavailable: %v", err)
					}
				}
				if condition == "directory metadata" {
					err = os.Mkdir(path, 0o700)
				} else {
					err = os.WriteFile(path, data, 0o600)
				}
				if err != nil {
					t.Fatal(err)
				}
			}
			if _, err := manifest.RemoveNamed(name); err != nil {
				t.Fatal(err)
			}
			if condition == "unavailable store" {
				if err := os.Rename(source.Blobs, source.Blobs+"-unmounted"); err != nil {
					t.Fatal(err)
				}
			}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			if condition == "canceled" {
				cancel()
			}
			if got, want := removedCacheModel(ctx, dir), condition == "removed"; got != want {
				t.Fatalf("removedCacheModel = %v, want %v", got, want)
			}
		})
	}
}

// Run in a subprocess so the OS, rather than our close path, releases ownership.
func TestCacheDiskStoreCrashHelper(t *testing.T) {
	root := os.Getenv("OLLAMA_TEST_DISK_STORE")
	if root == "" {
		return
	}
	s, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("shared"), 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	s.limit, s.reserve = 1000, 0
	path := filepath.Join(s.dir, ".pending-crash")
	reservation, err := s.reserveWrite(context.Background(), path, 600)
	if err != nil {
		t.Fatal(err)
	}
	defer reservation.Close()
	if err := os.WriteFile(path, []byte("incomplete tensor"), 0o600); err != nil {
		t.Fatal(err)
	}
	fmt.Println("reserved")
	_, _ = bufio.NewReader(os.Stdin).ReadByte()
}

func TestCacheDiskStoreConcurrentStartupCleanup(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_KV_CACHE_DIR", root)
	t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", "1")
	t.Setenv("OLLAMA_KV_CACHE_POLICY", "balanced")
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	const peers = 8
	var ready, finished sync.WaitGroup
	ready.Add(peers)
	finished.Add(peers)
	results := make(chan error, peers)
	for i := range peers {
		go func() {
			defer finished.Done()
			// Different build IDs race startup GC while every live model owns
			// a checkpoint. Per-file restore locks protect all eight files.
			namespace := fmt.Sprintf("%064x-%064x", i, 99)
			s, err := openCacheDiskStore(ctx, root, namespace, 0, checkpointDiskTTL)
			if err != nil {
				ready.Done()
				results <- err
				return
			}
			defer s.close()
			path := filepath.Join(s.dir, "sealed.kv")
			err = os.WriteFile(path, []byte(namespace), 0o600)
			if err == nil {
				var reader *os.File
				reader, err = lockCheckpoint(path, false)
				if err == nil && reader != nil {
					defer reader.Close()
				}
			}
			ready.Done()
			ready.Wait()
			if err == nil {
				err = PruneCache(t.Context())
			}
			if err == nil {
				var data []byte
				data, err = os.ReadFile(path)
				if err == nil && string(data) != namespace {
					err = fmt.Errorf("namespace %s checkpoint changed", namespace)
				}
			}
			results <- err
		}()
	}
	for range peers {
		if err := <-results; err != nil {
			t.Error(err)
		}
	}
	finished.Wait()
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	files, err := filepath.Glob(filepath.Join(root, "*", "*.kv"))
	if err != nil || len(files) != 0 {
		t.Fatalf("inactive checkpoints exceeding the budget survived GC: %v %v", files, err)
	}
}

func TestCacheDiskStorePeerCrash(t *testing.T) {
	root := t.TempDir()
	peer, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("shared"), 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer peer.close()
	peer.limit, peer.reserve = 1000, 0
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe, "-test.run=^TestCacheDiskStoreCrashHelper$")
	cmd.Env = append(os.Environ(), "OLLAMA_TEST_DISK_STORE="+root)
	cmd.Stderr = os.Stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	defer stdin.Close()
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = cmd.Process.Kill(); _ = cmd.Wait() }()
	line, err := bufio.NewReader(stdout).ReadString('\n')
	if err != nil || line != "reserved\n" {
		t.Fatalf("child reservation: %q %v", line, err)
	}
	path := filepath.Join(peer.dir, ".pending-survivor")
	if _, err := peer.reserveWrite(ctx, path, 600); err == nil {
		t.Fatal("evicted live peer reservation")
	}
	if err := cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	_ = cmd.Wait()
	reservation, err := peer.reserveWrite(ctx, path, 600)
	if err != nil {
		t.Fatalf("dead peer blocks surviving runner: %v", err)
	}
	defer reservation.Close()
	for _, name := range []string{".pending-crash", ".pending-crash.reservation"} {
		if _, err := os.Stat(filepath.Join(peer.dir, name)); !os.IsNotExist(err) {
			t.Fatalf("abandoned file survived: %s: %v", name, err)
		}
	}
}

func TestCacheDiskStoreReservationsAndActiveProtection(t *testing.T) {
	root := t.TempDir()
	a, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("a"), 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer a.close()
	b, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("b"), 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer b.close()
	a.limit, b.limit = 1000, 1000
	a.reserve, b.reserve = 0, 0
	ctx := context.Background()
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := a.reserveWrite(cancelled, filepath.Join(a.dir, ".pending-cancelled"), 600); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled reservation: %v", err)
	}
	pending, err := a.reserveWrite(ctx, filepath.Join(a.dir, ".pending-a"), 600)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := b.reserveWrite(ctx, filepath.Join(b.dir, ".pending-b"), 600); err == nil {
		t.Fatal("concurrent reservations exceeded budget")
	}
	if err := pending.Close(); err != nil {
		t.Fatal(err)
	}
	saved := filepath.Join(a.dir, "saved.kv")
	if err := os.WriteFile(saved, make([]byte, 600), 0o600); err != nil {
		t.Fatal(err)
	}
	reader, err := lockCheckpoint(saved, false)
	if err != nil || reader == nil {
		t.Fatalf("lock checkpoint: %v", err)
	}
	defer reader.Close()
	if _, err := b.reserveWrite(ctx, filepath.Join(b.dir, ".pending-b"), 600); err == nil {
		t.Fatal("evicted active peer checkpoint")
	}
	if _, err := os.Stat(saved); err != nil {
		t.Fatal("active peer file removed")
	}
	reader.Close()
	reservation, err := b.reserveWrite(ctx, filepath.Join(b.dir, ".pending-b"), 600)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(saved); !os.IsNotExist(err) {
		t.Fatalf("inactive checkpoint was not evicted: %v", err)
	}
	reservation.Close()
}

func TestCacheDiskStoreCrashCleanupAndBuildChange(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_KV_CACHE_DIR", root)
	t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", "1024")
	t.Setenv("OLLAMA_KV_CACHE_POLICY", "balanced")
	oldNamespace := strings.Repeat("a", 64) + "-" + strings.Repeat("b", 64)
	old, err := openCacheDiskStore(t.Context(), root, oldNamespace, 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer old.close()
	staging := filepath.Join(old.dir, ".pending-interrupted")
	saved := staging + ".kv"
	reservation, err := old.reserveWrite(t.Context(), staging, 4096)
	if err != nil {
		t.Fatal(err)
	}
	defer reservation.Close()
	for _, path := range []string{staging, saved} {
		if err := os.WriteFile(path, []byte("checkpoint"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	// Reopening while a peer is alive must preserve its staging files.
	peer, err := openCacheDiskStore(t.Context(), root, oldNamespace, 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	peer.close()
	if _, err := os.Stat(staging); err != nil {
		t.Fatalf("removed live staging file: %v", err)
	}
	// Process death releases the writer lock without unlinking its files.
	reservation.File.Close()
	old.close()
	old, err = openCacheDiskStore(t.Context(), root, oldNamespace, 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer old.close()
	for _, path := range []string{staging, staging + ".reservation"} {
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("abandoned staging file survived: %s: %v", path, err)
		}
	}
	current, err := openCacheDiskStore(t.Context(), root, strings.Repeat("c", 64)+"-"+strings.Repeat("b", 64), 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer current.close()
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(saved); err != nil {
		t.Fatalf("purged active older runner: %v", err)
	}
	old.close()
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(saved); err != nil {
		t.Fatalf("removed another build's cache within the budget: %v", err)
	}
	t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", "1")
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(saved); !os.IsNotExist(err) {
		t.Fatalf("inactive cache exceeding the budget survived GC: %v", err)
	}
}

func TestCacheDiskStoreConcurrentReservations(t *testing.T) {
	root := t.TempDir()
	const peers = 8
	stores := make([]*cacheDiskStore, peers)
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	started := make(chan error, peers)
	start := make(chan struct{})
	for i := range stores {
		go func() {
			<-start
			s, err := openCacheDiskStore(ctx, root, cacheTestNamespace("same-model"), 0, checkpointDiskTTL)
			if err == nil {
				s.limit, s.reserve = 1000, 0
				stores[i] = s
			}
			started <- err
		}()
	}
	close(start)
	for range peers {
		if err := <-started; err != nil {
			t.Error(err)
		}
	}
	for _, s := range stores {
		if s != nil {
			defer s.close()
		}
	}
	if t.Failed() {
		return
	}
	results := make(chan *cacheReservation, peers)
	for i, s := range stores {
		go func() {
			r, _ := s.reserveWrite(ctx, filepath.Join(s.dir, fmt.Sprintf(".pending-%d", i)), 600)
			results <- r
		}()
	}
	var admitted []*cacheReservation
	for range peers {
		if r := <-results; r != nil {
			admitted = append(admitted, r)
			defer r.Close()
		}
	}
	if len(admitted) != 1 {
		t.Fatalf("admitted %d writes that collectively exceed the shared quota", len(admitted))
	}
}

func TestCacheDiskStoreStartupWaitsForAllocation(t *testing.T) {
	root := t.TempDir()
	s, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("same-model"), 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer s.close()
	guard, err := s.lock(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	defer guard.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	peer, err := openCacheDiskStore(ctx, root, cacheTestNamespace("same-model"), 0, checkpointDiskTTL)
	if peer != nil {
		peer.close()
	}
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("startup bypassed namespace coordination: %v", err)
	}
	guard.Close()
	peer, err = openCacheDiskStore(t.Context(), root, cacheTestNamespace("same-model"), 0, checkpointDiskTTL)
	if err != nil {
		t.Fatalf("startup after releasing allocation: %v", err)
	}
	peer.close()
}

func TestCacheDiskStoreRejectsEscapingPaths(t *testing.T) {
	root := t.TempDir()
	for _, namespace := range []string{"", ".", "..", "../outside", `..\outside`, "/absolute"} {
		if s, err := openCacheDiskStore(t.Context(), root, namespace, 0, checkpointDiskTTL); err == nil {
			s.close()
			t.Fatalf("accepted namespace %q", namespace)
		}
	}
	s, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("model"), 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer s.close()
	for _, path := range []string{filepath.Join(root, ".pending-outside"), filepath.Join(s.dir, "saved.kv"), filepath.Join(s.dir, ".pending-1.reservation")} {
		if r, err := s.reserveWrite(context.Background(), path, 1); err == nil {
			r.Close()
			t.Fatalf("accepted staging path %q", path)
		}
	}
}

func TestCacheDiskStoreStartupPrunesLeastRecentlyUsed(t *testing.T) {
	for _, limit := range []int64{1000, 900, 700, 500, 100} {
		t.Run(fmt.Sprint(limit), func(t *testing.T) {
			root := t.TempDir()
			active, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("active"), 0, checkpointDiskTTL)
			if err != nil {
				t.Fatal(err)
			}
			defer active.close()
			files := []struct {
				model string
				name  string
				used  int64
				keep  bool
			}{
				{"active", "old", 0, limit >= 1000},
				{"current", "old", 1, limit >= 900},
				{"current", "new", 2, limit >= 700},
				{"unloaded", "old", 3, limit >= 500},
				{"unloaded", "new", 4, limit >= 200},
			}
			for _, f := range files {
				dir := filepath.Join(root, cacheTestNamespace(f.model))
				if err := os.MkdirAll(dir, 0o700); err != nil {
					t.Fatal(err)
				}
				path := filepath.Join(dir, f.name+".kv")
				if err := os.WriteFile(path, make([]byte, 200), 0o600); err != nil {
					t.Fatal(err)
				}
				used := time.Now().Add(-time.Hour + time.Duration(f.used)*time.Minute)
				if err := os.Chtimes(path, used, used); err != nil {
					t.Fatal(err)
				}
			}
			// All models share one budget and the same oldest-first order.
			current, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("current"), limit, checkpointDiskTTL)
			if err != nil {
				t.Fatal(err)
			}
			defer current.close()
			for _, f := range files {
				_, err := os.Stat(filepath.Join(root, cacheTestNamespace(f.model), f.name+".kv"))
				if f.keep && err != nil || !f.keep && !os.IsNotExist(err) {
					t.Errorf("%s/%s: keep=%v, stat=%v", f.model, f.name, f.keep, err)
				}
			}
		})
	}
}

func TestCacheDiskStoreTrimFreeSpace(t *testing.T) {
	root := t.TempDir()
	s, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("current"), 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer s.close()
	dir := filepath.Join(root, cacheTestNamespace("unloaded"))
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	old := filepath.Join(dir, "old.kv")
	if err := os.WriteFile(old, []byte("checkpoint"), 0o600); err != nil {
		t.Fatal(err)
	}
	// An unreachable reserve exercises free-space cleanup without filling disk.
	s.reserve = math.MaxInt64
	if r, err := s.reserveWrite(t.Context(), filepath.Join(s.dir, ".pending-impossible"), 1024); err == nil {
		r.Close()
		t.Fatal("admitted a write that cannot satisfy the free-space reserve")
	}
	if _, err := os.Stat(old); err != nil {
		t.Fatalf("impossible write discarded useful history: %v", err)
	}
	// Ordinary pressure cleanup must still reclaim space, even if it cannot
	// reach the reserve. Only admission of a new write preserves useful history.
	guard, err := s.lock(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	defer guard.Close()
	fits, err := s.trim(t.Context(), 0, false)
	if err != nil || fits {
		t.Fatalf("trim: fits=%v, error=%v", fits, err)
	}
	if _, err := os.Stat(old); !os.IsNotExist(err) {
		t.Fatalf("free-space shortfall kept the unloaded checkpoint: %v", err)
	}
}

func TestCacheDiskStoreStartupWithLivePeer(t *testing.T) {
	root := t.TempDir()
	peer, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("current"), 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer peer.close()
	current := filepath.Join(peer.dir, "keep.kv")
	if err := os.WriteFile(current, make([]byte, 300), 0o600); err != nil {
		t.Fatal(err)
	}
	reader, err := lockCheckpoint(current, false)
	if err != nil || reader == nil {
		t.Fatalf("lock current: %v", err)
	}
	defer reader.Close()
	other := filepath.Join(root, cacheTestNamespace("unloaded"))
	if err := os.Mkdir(other, 0o700); err != nil {
		t.Fatal(err)
	}
	old := filepath.Join(other, "old.kv")
	if err := os.WriteFile(old, make([]byte, 200), 0o600); err != nil {
		t.Fatal(err)
	}
	s, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("current"), 300, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer s.close()
	if _, err := os.Stat(current); err != nil {
		t.Fatalf("live peer checkpoint removed: %v", err)
	}
	if _, err := os.Stat(old); !os.IsNotExist(err) {
		t.Fatalf("startup did not reclaim inactive cache: %v", err)
	}
}

func TestPruneCache(t *testing.T) {
	root := filepath.Join(t.TempDir(), "cache")
	t.Setenv("OLLAMA_KV_CACHE_DIR", root)
	t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", "1024")
	t.Setenv("OLLAMA_KV_CACHE_POLICY", "balanced")
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(root); !os.IsNotExist(err) {
		t.Fatalf("startup created an unused cache directory: %v", err)
	}
	dir := filepath.Join(root, strings.Repeat("a", 64)+"-"+strings.Repeat("b", 64))
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	old := filepath.Join(dir, "old.kv")
	newer := filepath.Join(dir, "new.kv")
	pending := filepath.Join(dir, ".pending-abandoned")
	for _, path := range []string{old, newer, pending} {
		if err := os.WriteFile(path, make([]byte, 600), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Chtimes(old, time.Unix(1, 0), time.Unix(1, 0)); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := PruneCache(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled startup prune: %v", err)
	}
	for _, path := range []string{old, newer, pending} {
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("canceled startup removed %s: %v", path, err)
		}
	}
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{old, pending} {
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("startup retained %s: %v", path, err)
		}
	}
	if _, err := os.Stat(newer); err != nil {
		t.Fatalf("startup evicted more than needed: %v", err)
	}
}

func TestPruneCacheDisabled(t *testing.T) {
	for _, ttl := range []string{"", "2h"} {
		t.Run("ttl="+ttl, func(t *testing.T) {
			root := t.TempDir()
			t.Setenv("OLLAMA_KV_CACHE_DIR", root)
			t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", "0")
			t.Setenv("OLLAMA_KV_CACHE_DISK_TTL", ttl)
			t.Setenv("OLLAMA_KV_CACHE_POLICY", "balanced")
			if newRunnerCheckpoints(nil) != nil {
				t.Fatal("disk caching must remain disabled")
			}
			dir := filepath.Join(root, cacheTestNamespace("disabled"))
			if err := os.Mkdir(dir, 0o700); err != nil {
				t.Fatal(err)
			}
			age := 25 * time.Hour
			if ttl != "" {
				age = 3 * time.Hour
			}
			for name, age := range map[string]time.Duration{"expired": age, "recent": time.Hour} {
				path := filepath.Join(dir, name+".kv")
				if err := os.WriteFile(path, []byte("checkpoint"), 0o600); err != nil {
					t.Fatal(err)
				}
				used := time.Now().Add(-age)
				if err := os.Chtimes(path, used, used); err != nil {
					t.Fatal(err)
				}
			}
			if err := PruneCache(t.Context()); err != nil {
				t.Fatal(err)
			}
			if _, err := os.Stat(filepath.Join(dir, "expired.kv")); !os.IsNotExist(err) {
				t.Fatalf("disabled cache kept expired checkpoint: %v", err)
			}
			if _, err := os.Stat(filepath.Join(dir, "recent.kv")); err != nil {
				t.Fatalf("disabled cache lost recent checkpoint: %v", err)
			}
		})
	}
}

func TestCacheDiskStoreOversizedAutomaticWriteKeepsHistory(t *testing.T) {
	root := t.TempDir()
	s, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("current"), 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer s.close()
	dir := filepath.Join(root, cacheTestNamespace("unloaded"))
	if err := os.Mkdir(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "saved.kv")
	if err := os.WriteFile(path, []byte("checkpoint"), 0o600); err != nil {
		t.Fatal(err)
	}
	if r, err := s.reserveWrite(t.Context(), filepath.Join(s.dir, ".pending-too-large"), math.MaxInt64); err == nil {
		r.Close()
		t.Fatal("admitted an oversized checkpoint")
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("impossible admission discarded useful history: %v", err)
	}
}

func TestCacheDiskStoreReservationsKeepHistory(t *testing.T) {
	root := t.TempDir()
	s, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("current"), 1000, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer s.close()
	r, err := s.reserveWrite(t.Context(), filepath.Join(s.dir, ".pending-first"), 800)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	dir := filepath.Join(root, cacheTestNamespace("unloaded"))
	if err := os.Mkdir(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "saved.kv")
	if err := os.WriteFile(path, make([]byte, 100), 0o600); err != nil {
		t.Fatal(err)
	}
	if r, err := s.reserveWrite(t.Context(), filepath.Join(s.dir, ".pending-second"), 300); err == nil {
		r.Close()
		t.Fatal("admitted conflicting reservations")
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("impossible admission discarded useful history: %v", err)
	}
}

func TestPruneCacheIgnoresUnrelatedFiles(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_KV_CACHE_DIR", root)
	t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", "1")
	t.Setenv("OLLAMA_KV_CACHE_POLICY", "balanced")
	namespace := cacheTestNamespace("model")
	live, err := openCacheDiskStore(t.Context(), root, namespace, 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer live.close()
	paths := []string{
		"other/saved.kv", "other/notes", "other/notes.reservation", "other/.pending-write",
		"not-a-digest-" + strings.Repeat("a", 116) + "/saved.kv",
		namespace + "/notes", namespace + "/notes.reservation",
		namespace + "/.pending-published.kv.reservation",
	}
	for _, path := range paths {
		path = filepath.Join(root, path)
		if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, make([]byte, 9), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	for _, path := range paths {
		if info, err := os.Stat(filepath.Join(root, path)); err != nil || info.Size() != 9 {
			t.Errorf("unrelated file %q changed: %v", path, err)
		}
	}
	if _, err := os.Stat(filepath.Join(root, "other", ".active")); !os.IsNotExist(err) {
		t.Fatalf("cleanup touched an unrelated directory: %v", err)
	}
}

func TestCacheDiskTTL(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_KV_CACHE_DIR", root)
	t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", "1GiB")
	t.Setenv("OLLAMA_KV_CACHE_DISK_TTL", "24h")
	s, err := openCacheDiskStore(t.Context(), root, cacheTestNamespace("loaded"), 0, checkpointDiskTTL)
	if err != nil {
		t.Fatal(err)
	}
	defer s.close()
	oldBuild := filepath.Join(root, strings.Repeat("a", 64)+"-"+strings.Repeat("b", 64))
	if err := os.MkdirAll(oldBuild, 0o700); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		dir, name string
		age       time.Duration
	}{
		{s.dir, "expired", 25 * time.Hour},
		{s.dir, "recent", 23 * time.Hour},
		{s.dir, "restoring", 25 * time.Hour},
		{oldBuild, "old-build", 25 * time.Hour},
	} {
		path := filepath.Join(tt.dir, tt.name+".kv")
		if err := os.WriteFile(path, []byte("checkpoint"), 0o600); err != nil {
			t.Fatal(err)
		}
		used := time.Now().Add(-tt.age)
		if err := os.Chtimes(path, used, used); err != nil {
			t.Fatal(err)
		}
	}
	restoring := filepath.Join(s.dir, "restoring.kv")
	reader, err := lockCheckpoint(restoring, false)
	if err != nil || reader == nil {
		t.Fatalf("lock restore: %v", err)
	}
	defer reader.Close()
	// An aged partial write remains protected by its reservation, even during GC.
	pending := filepath.Join(s.dir, ".pending-live")
	reservation, err := s.reserveWrite(t.Context(), pending, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer reservation.Close()
	if err := os.WriteFile(pending, []byte("partial"), 0o600); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-48 * time.Hour)
	if err := os.Chtimes(pending, old, old); err != nil {
		t.Fatal(err)
	}
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{filepath.Join(s.dir, "expired.kv"), filepath.Join(oldBuild, "old-build.kv")} {
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Errorf("expired file survived: %s: %v", path, err)
		}
	}
	for _, path := range []string{restoring, pending, filepath.Join(s.dir, "recent.kv")} {
		if _, err := os.Stat(path); err != nil {
			t.Errorf("protected/recent file removed: %s: %v", path, err)
		}
	}
	reader.Close()
	if err := PruneCache(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(restoring); !os.IsNotExist(err) {
		t.Fatalf("expired restore survived after release: %v", err)
	}
}

func TestRunCacheCleanup(t *testing.T) {
	t.Setenv("OLLAMA_KV_CACHE_DIR", t.TempDir())
	t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", "0")
	t.Setenv("OLLAMA_KV_CACHE_DISK_TTL", "24h")
	t.Setenv("OLLAMA_NOPRUNE", "")
	policy, _, err := loadCachePolicy()
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(policy.dir, cacheTestNamespace("timer"))
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		events := make(chan struct{}, 1)
		done := make(chan struct{})
		go func() { defer close(done); RunCacheCleanup(ctx, events) }()
		for _, trigger := range []string{"event", "timer"} {
			path := filepath.Join(dir, trigger+".kv")
			if err := os.WriteFile(path, []byte("checkpoint"), 0o600); err != nil {
				t.Fatal(err)
			}
			old := time.Now().Add(-25 * time.Hour)
			if err := os.Chtimes(path, old, old); err != nil {
				t.Fatal(err)
			}
			if trigger == "event" {
				events <- struct{}{}
			} else {
				time.Sleep(checkpointReapInterval)
			}
			synctest.Wait()
			if _, err := os.Stat(path); !os.IsNotExist(err) {
				t.Fatalf("%s did not reap: %v", trigger, err)
			}
		}
		cancel()
		<-done
	})
}
