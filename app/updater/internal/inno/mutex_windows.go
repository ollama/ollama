package inno

import (
	"errors"

	"golang.org/x/sys/windows"
)

// CheckRunning probes SetupMutex in app/ollama.iss before asking the app to exit.
func CheckRunning() error {
	name, err := windows.UTF16PtrFromString("OllamaSetupMutex")
	if err != nil {
		return err
	}
	h, err := windows.OpenMutex(windows.SYNCHRONIZE, false, name)
	if errors.Is(err, windows.ERROR_FILE_NOT_FOUND) {
		return nil
	}
	if err != nil {
		return err
	}
	windows.CloseHandle(h)
	return errors.New("another Ollama installer is running")
}
