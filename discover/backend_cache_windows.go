//go:build windows

package discover

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/ollama/ollama/ml"
	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/registry"
)

var displayClassGUID = windows.GUID{
	Data1: 0x4d36e968,
	Data2: 0xe325,
	Data3: 0x11ce,
	Data4: [8]byte{0xbf, 0xc1, 0x08, 0x00, 0x2b, 0xe1, 0x03, 0x18},
}

func loadBackendCachePlatform(candidateCount int) backendCachePlatform {
	lookup := os.Getenv
	platform := backendCachePlatform{
		goos:             runtime.GOOS,
		libraryRoot:      ml.LibOllamaPath,
		config:           discoveryConfigFor(runtime.GOOS, runtime.GOARCH, lookup),
		overridesPresent: discoveryOverridesPresent(lookup),
	}
	if candidateCount <= 1 || platform.overridesPresent {
		return platform
	}
	path, err := gpuDiscoveryHintPath()
	if err != nil {
		platform.cachePathErr = err
		return platform
	}
	platform.cachePath = path
	platform.display, platform.displayErr = presentDisplayIdentity()
	return platform
}

func gpuDiscoveryHintPath() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	if strings.TrimSpace(base) == "" {
		return "", errors.New("empty user cache directory")
	}
	return filepath.Join(base, "ollama", "gpu-discovery.json"), nil
}

func presentDisplayIdentity() (displayIdentity, error) {
	deviceInfoSet, err := windows.SetupDiGetClassDevsEx(&displayClassGUID, "", 0, windows.DIGCF_PRESENT, 0, "")
	if err != nil {
		return displayIdentity{}, err
	}
	defer deviceInfoSet.Close()

	var identity displayIdentity
	count := 0
	for index := 0; ; index++ {
		deviceData, err := windows.SetupDiEnumDeviceInfo(deviceInfoSet, index)
		if errors.Is(err, windows.ERROR_NO_MORE_ITEMS) {
			break
		}
		if err != nil {
			return displayIdentity{}, err
		}
		count++
		if count > 1 {
			return displayIdentity{}, errors.New("multiple present display devices")
		}
		instanceID, err := windows.SetupDiGetDeviceInstanceId(deviceInfoSet, deviceData)
		if err != nil {
			return displayIdentity{}, err
		}
		identity.InstanceID = strings.ToLower(strings.TrimSpace(instanceID))
		if !strings.HasPrefix(identity.InstanceID, `pci\`) ||
			!strings.Contains(identity.InstanceID, displayClassNVIDIAID) {
			return displayIdentity{}, errors.New("present display device is not a PCI NVIDIA adapter")
		}
		keyHandle, err := windows.SetupDiOpenDevRegKey(deviceInfoSet, deviceData, windows.DICS_FLAG_GLOBAL, 0, windows.DIREG_DRV, windows.KEY_READ)
		if err != nil {
			return displayIdentity{}, err
		}
		driverKey := registry.Key(keyHandle)
		driverVersion, _, versionErr := driverKey.GetStringValue("DriverVersion")
		closeErr := driverKey.Close()
		if versionErr != nil {
			return displayIdentity{}, versionErr
		}
		if closeErr != nil {
			return displayIdentity{}, closeErr
		}
		identity.DriverVersion = strings.TrimSpace(driverVersion)
	}
	if count != 1 || !validDisplayIdentity(identity) {
		return displayIdentity{}, errors.New("no single present PCI NVIDIA display adapter")
	}
	return identity, nil
}
