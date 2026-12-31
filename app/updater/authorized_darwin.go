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

// runHelper starts the installer as root. Another program running as the app's
// owner could replace the installer after we check it, so only system tools run
// until root has a private copy with our signature. macOS clears the copy from
// root's temporary folder.
const runHelper = `dir=$(/usr/bin/mktemp -d) &&
/bin/cp -X "$1" "$dir/OllamaUpdate" &&
/usr/bin/codesign --verify --strict --all-architectures -R="$2" "$dir/OllamaUpdate" &&
exec "$dir/OllamaUpdate" "$3" "$4"`

const helperRequirement = `identifier "com.ollama.ollama.update" and anchor apple generic and ` +
	`certificate 1[field.1.2.840.113635.100.6.2.6] exists and ` +
	`certificate leaf[field.1.2.840.113635.100.6.1.13] exists and ` +
	`certificate leaf[subject.OU] = "3MU9H2V9Y9"`

func submitUpdateHelper(socket string) error {
	path, script, requirement := C.CString(socket), C.CString(runHelper), C.CString(helperRequirement)
	defer C.free(unsafe.Pointer(path))
	defer C.free(unsafe.Pointer(script))
	defer C.free(unsafe.Pointer(requirement))
	if status := C.submitUpdateHelper(path, script, requirement); status == C.errAuthorizationCanceled {
		return context.Canceled
	} else if status != 0 {
		return fmt.Errorf("authorize macOS update (status %d)", status)
	}
	return nil
}

func requestAuthorizedInstall(archive *os.File, original os.FileInfo, submit func(string) error) error {
	return mapBundleError(macupdate.RequestAuthorizedInstall(archive, original, submit))
}
