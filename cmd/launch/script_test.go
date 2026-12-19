package launch

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

var scriptCache struct {
	sync.Mutex
	dir   string
	files map[string]string
}

// linkScript installs an executable shell script at path as a symlink to a
// shared copy with the same content. macOS checks each new executable on its
// first run, which costs far more than running an already-checked one.
func linkScript(t *testing.T, path, content string) {
	t.Helper()
	scriptCache.Lock()
	defer scriptCache.Unlock()
	sum := sha256.Sum256([]byte(content))
	key := hex.EncodeToString(sum[:])
	cached, ok := scriptCache.files[key]
	if !ok {
		cached = filepath.Join(scriptCache.dir, key)
		// Read-only, so a test cannot rewrite every other test's copy.
		if err := os.WriteFile(cached, []byte(content), 0o555); err != nil {
			t.Fatal(err)
		}
		scriptCache.files[key] = cached
	}
	if err := os.Symlink(cached, path); err != nil {
		t.Fatal(err)
	}
}

// setupScriptCache runs before any test, while TMPDIR is still the
// process's own: tests point TMPDIR at directories they delete.
func setupScriptCache() (cleanup func(), err error) {
	dir, err := os.MkdirTemp("", "launch-scripts")
	if err != nil {
		return nil, err
	}
	scriptCache.dir, scriptCache.files = dir, map[string]string{}
	return func() { os.RemoveAll(dir) }, nil
}
