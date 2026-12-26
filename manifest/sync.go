package manifest

import (
	"os"
	"runtime"
)

// SyncDir flushes a directory entry so a rename survives a power loss.
func SyncDir(dir string) error {
	if runtime.GOOS == "windows" {
		return nil
	}
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	defer d.Close()
	return d.Sync()
}
