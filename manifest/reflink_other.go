//go:build !darwin && !linux

package manifest

import "os"

func platformCloneFileToTemp(src *os.File, dir string) (string, error) {
	return "", errReflinkUnsupported
}
