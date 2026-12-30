package updater

// #include "updater_darwin.h"
import "C"

import (
	"context"
	"fmt"
	"os"
	"unsafe"

	"github.com/ollama/ollama/app/internal/macupdate"
)

func submitUpdateHelper(socket string) error {
	path := C.CString(socket)
	defer C.free(unsafe.Pointer(path))
	if status := C.submitUpdateHelper(path); status == C.errAuthorizationCanceled {
		return context.Canceled
	} else if status != 0 {
		return fmt.Errorf("authorize macOS update (status %d)", status)
	}
	return nil
}

func requestAuthorizedInstall(archive *os.File, original os.FileInfo, submit func(string) error) error {
	return mapBundleError(macupdate.RequestAuthorizedInstall(archive, original, submit))
}
