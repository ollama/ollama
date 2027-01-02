//go:build windows

package llm

import (
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"unsafe"

	"golang.org/x/sys/windows"
)

const windowsROCmHIPEnv = "OLLAMA_ROCM_HIP"

// In preference order. Each HIP major uses a specific COMGR DLL.
var windowsROCmDLLs = []struct{ hip, comgr string }{
	{"amdhip64_7.dll", "amd_comgr_3.dll"},
	{"amdhip64_6.dll", "amd_comgr_2.dll"},
	{"amdhip64.dll", "amd_comgr.dll"},
}

type windowsFileVersion struct {
	ms uint32
	ls uint32
}

type windowsVersionTranslation struct {
	language uint16
	codePage uint16
}

func adjustPlatformLibraryPaths(paths, gpuLibs []string, env map[string]string) []string {
	// Windows searches System32 before PATH for dependencies of ggml-hip.
	// Pass the choice to llama-server so it can load HIP before GGML does.
	env[windowsROCmHIPEnv] = ""
	backend := env["GGML_BACKEND_PATH"]
	switch strings.ToLower(filepath.Base(backend)) {
	case "ggml-hip.dll", "libggml-hip.dll":
		path, _, err := WindowsROCmRuntimeDLLs(filepath.Dir(backend))
		if err != nil {
			slog.Debug("Windows ROCm runtime selection unavailable", "error", err)
		} else {
			env[windowsROCmHIPEnv] = path
		}
	}
	return adjustWindowsVulkanLibraryPaths(paths, gpuLibs)
}

// WindowsROCmRuntimeDLLs returns the absolute HIP and COMGR paths for a GGML
// backend. Consider only that backend's directory and the Windows driver.
func WindowsROCmRuntimeDLLs(backendDir string) (hip, comgr string, err error) {
	backendDir, err = filepath.Abs(backendDir)
	if err != nil {
		return "", "", err
	}
	systemDir, err := windows.GetSystemDirectory()
	if err != nil {
		return "", "", err
	}
	return windowsROCmRuntimeDLLs(backendDir, systemDir, readWindowsFileVersion)
}

// The bundled HIP name determines the ABI the backend imports. Only consider
// the same name from the driver, never a runtime from PATH or an SDK.
func windowsROCmRuntimeDLLs(
	backendDir, systemDir string,
	version func(string) (windowsFileVersion, bool),
) (hip, comgr string, err error) {
	for _, dll := range windowsROCmDLLs {
		bundled := filepath.Join(backendDir, dll.hip)
		if !fileExists(bundled) {
			continue
		}
		system := filepath.Join(systemDir, dll.hip)
		preferred := bundled
		bundledVer, bundledOK := version(bundled)
		systemVer, systemOK := version(system)
		if bundledOK && systemOK && systemVer.Compare(bundledVer) > 0 &&
			systemCOMGRCompatible(backendDir, systemDir, dll.comgr, version) {
			preferred = system
		}
		slog.Debug("preferred Windows ROCm runtime", "path", preferred,
			"bundled_version", bundledVer.String(), "system_version", systemVer.String())
		return preferred, filepath.Join(filepath.Dir(preferred), dll.comgr), nil
	}

	for _, dll := range windowsROCmDLLs {
		hip = filepath.Join(systemDir, dll.hip)
		comgr = filepath.Join(systemDir, dll.comgr)
		if fileExists(hip) && fileExists(comgr) {
			slog.Debug("preferred Windows ROCm runtime", "path", hip)
			return hip, comgr, nil
		}
	}
	return "", "", errors.New("no HIP and COMGR runtime pair found")
}

func systemCOMGRCompatible(bundledDir, systemDir, name string, version func(string) (windowsFileVersion, bool)) bool {
	system := filepath.Join(systemDir, name)
	if !fileExists(system) {
		slog.Debug("keeping bundled ROCm runtime because system COMGR is missing", "path", system)
		return false
	}

	// Some bundled COMGR builds have no version resource. That alone
	// shouldn't rule out a newer HIP with a matching driver COMGR.
	bundledVer, bundledOK := version(filepath.Join(bundledDir, name))
	systemVer, systemOK := version(system)
	if !systemOK || (bundledOK && systemVer.Compare(bundledVer) < 0) {
		slog.Debug("keeping bundled ROCm runtime because system COMGR is unversioned or older",
			"bundled_version", bundledVer.String(), "system_version", systemVer.String())
		return false
	}
	return true
}

func insertPathBefore(paths []string, insert, before string) []string {
	insert = filepath.Clean(insert)
	before = filepath.Clean(before)
	insertKey := strings.ToLower(insert)
	beforeKey := strings.ToLower(before)

	out := make([]string, 0, len(paths)+1)
	inserted := false
	for _, path := range paths {
		clean := filepath.Clean(path)
		key := strings.ToLower(clean)
		if key == insertKey {
			continue
		}
		if !inserted && key == beforeKey {
			out = append(out, insert)
			inserted = true
		}
		out = append(out, path)
	}
	if !inserted {
		out = append(out, insert)
	}
	return out
}

func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

func readWindowsFileVersion(path string) (windowsFileVersion, bool) {
	var zero windows.Handle
	infoSize, err := windows.GetFileVersionInfoSize(path, &zero)
	if err != nil || infoSize == 0 {
		return windowsFileVersion{}, false
	}

	versionInfo := make([]byte, infoSize)
	if err := windows.GetFileVersionInfo(path, 0, infoSize, unsafe.Pointer(&versionInfo[0])); err != nil {
		return windowsFileVersion{}, false
	}

	if version, ok := readWindowsStringFileVersion(versionInfo); ok {
		return version, true
	}

	var fixedInfo *windows.VS_FIXEDFILEINFO
	var fixedInfoLen uint32
	if err := windows.VerQueryValue(unsafe.Pointer(&versionInfo[0]), `\`, unsafe.Pointer(&fixedInfo), &fixedInfoLen); err != nil {
		return windowsFileVersion{}, false
	}
	if fixedInfo == nil {
		return windowsFileVersion{}, false
	}
	return windowsFileVersion{ms: fixedInfo.FileVersionMS, ls: fixedInfo.FileVersionLS}, true
}

func readWindowsStringFileVersion(versionInfo []byte) (windowsFileVersion, bool) {
	translations := windowsVersionTranslations(versionInfo)
	if len(translations) == 0 {
		translations = []windowsVersionTranslation{{language: 0x0409, codePage: 0x04b0}}
	}

	for _, translation := range translations {
		for _, name := range []string{"FileVersion", "ProductVersion"} {
			value, ok := windowsVersionString(versionInfo, translation, name)
			if !ok {
				continue
			}
			version, ok := parseWindowsFileVersionString(value)
			if ok {
				return version, true
			}
		}
	}

	return windowsFileVersion{}, false
}

func windowsVersionTranslations(versionInfo []byte) []windowsVersionTranslation {
	var translations *windowsVersionTranslation
	var translationsLen uint32
	if err := windows.VerQueryValue(unsafe.Pointer(&versionInfo[0]), `\VarFileInfo\Translation`, unsafe.Pointer(&translations), &translationsLen); err != nil {
		return nil
	}
	if translations == nil || translationsLen < uint32(unsafe.Sizeof(windowsVersionTranslation{})) {
		return nil
	}
	return unsafe.Slice(translations, int(translationsLen)/int(unsafe.Sizeof(windowsVersionTranslation{})))
}

func windowsVersionString(versionInfo []byte, translation windowsVersionTranslation, name string) (string, bool) {
	subBlock := fmt.Sprintf(`\StringFileInfo\%04x%04x\%s`, translation.language, translation.codePage, name)
	var value *uint16
	var valueLen uint32
	if err := windows.VerQueryValue(unsafe.Pointer(&versionInfo[0]), subBlock, unsafe.Pointer(&value), &valueLen); err != nil {
		return "", false
	}
	if value == nil || valueLen == 0 {
		return "", false
	}
	return windows.UTF16PtrToString(value), true
}

func parseWindowsFileVersionString(s string) (windowsFileVersion, bool) {
	parts := strings.FieldsFunc(s, func(r rune) bool {
		return r < '0' || r > '9'
	})
	if len(parts) < 2 {
		return windowsFileVersion{}, false
	}

	var version [4]uint16
	for i := 0; i < len(version) && i < len(parts); i++ {
		part, err := strconv.ParseUint(parts[i], 10, 16)
		if err != nil {
			return windowsFileVersion{}, false
		}
		version[i] = uint16(part)
	}

	return windowsFileVersion{
		ms: uint32(version[0])<<16 | uint32(version[1]),
		ls: uint32(version[2])<<16 | uint32(version[3]),
	}, true
}

func (v windowsFileVersion) Compare(other windowsFileVersion) int {
	if v.ms < other.ms {
		return -1
	}
	if v.ms > other.ms {
		return 1
	}
	if v.ls < other.ls {
		return -1
	}
	if v.ls > other.ls {
		return 1
	}
	return 0
}

func (v windowsFileVersion) String() string {
	if v.ms == 0 && v.ls == 0 {
		return ""
	}
	return fmt.Sprintf("%d.%d.%d.%d",
		(v.ms>>16)&0xffff,
		v.ms&0xffff,
		(v.ls>>16)&0xffff,
		v.ls&0xffff,
	)
}
