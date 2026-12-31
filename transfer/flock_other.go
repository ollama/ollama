//go:build !unix && !windows

package transfer

import (
	"fmt"
	"os"
)

const canRenameOpen = true

func tryLockFile(*os.File) bool { return true }

func openNoFollow(path string, flag int) (*os.File, error) {
	fi, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !fi.Mode().IsRegular() {
		return nil, fmt.Errorf("file %s is not a regular file", path)
	}
	return os.OpenFile(path, flag, 0)
}
