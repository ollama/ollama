package updater

import (
	"context"
	"crypto/x509"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"syscall"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	crypt32              = windows.NewLazySystemDLL("crypt32.dll")
	procCryptMsgGetParam = crypt32.NewProc("CryptMsgGetParam")
	procCryptMsgClose    = crypt32.NewProc("CryptMsgClose")
)

const cmsgSignerInfoParam = 6

type cmsgSignerInfo struct {
	Version                 uint32
	Issuer                  windows.CertNameBlob
	SerialNumber            windows.CryptIntegerBlob
	HashAlgorithm           windows.CryptAlgorithmIdentifier
	HashEncryptionAlgorithm windows.CryptAlgorithmIdentifier
	EncryptedHash           windows.CryptDataBlob
	AuthAttrs               cryptAttributes
	UnauthAttrs             cryptAttributes
}

type cryptAttributes struct {
	Count      uint32
	Attributes unsafe.Pointer
}

type OSVERSIONINFOEXW struct {
	dwOSVersionInfoSize uint32
	dwMajorVersion      uint32
	dwMinorVersion      uint32
	dwBuildNumber       uint32
	dwPlatformId        uint32
	szCSDVersion        [128]uint16
	wServicePackMajor   uint16
	wServicePackMinor   uint16
	wSuiteMask          uint16
	wProductType        uint8
	wReserved           uint8
}

func init() {
	VerifyDownload = verifyDownload
	localAppData := os.Getenv("LOCALAPPDATA")
	appDataDir := filepath.Join(localAppData, "Ollama")

	// Use a distinct update staging directory from the old desktop app
	// to avoid double upgrades on the transition
	UpdateStageDir = filepath.Join(appDataDir, "updates_v2")

	UpgradeLogFile = filepath.Join(appDataDir, "upgrade.log")
	Installer = "OllamaSetup.exe"
	UpgradeMarkerFile = filepath.Join(appDataDir, "upgraded")

	loadOSVersion()
}

func loadOSVersion() {
	UserAgentOS = "Windows"
	verInfo := OSVERSIONINFOEXW{}
	verInfo.dwOSVersionInfoSize = uint32(unsafe.Sizeof(verInfo))
	ntdll, err := windows.LoadDLL("ntdll.dll")
	if err != nil {
		slog.Warn("unable to find ntdll", "error", err)
		return
	}
	defer ntdll.Release()
	pRtlGetVersion, err := ntdll.FindProc("RtlGetVersion")
	if err != nil {
		slog.Warn("unable to locate RtlGetVersion", "error", err)
		return
	}
	status, _, err := pRtlGetVersion.Call(uintptr(unsafe.Pointer(&verInfo)))
	if status < 0x80000000 { // Success or Informational
		// Note: Windows 11 reports 10.0.22000 or newer
		UserAgentOS = fmt.Sprintf("Windows/%d.%d.%d", verInfo.dwMajorVersion, verInfo.dwMinorVersion, verInfo.dwBuildNumber)
	} else {
		slog.Warn("unable to get OS version", "error", err)
	}
}

func lockFile(f *os.File) error {
	err := windows.LockFileEx(windows.Handle(f.Fd()), windows.LOCKFILE_EXCLUSIVE_LOCK|windows.LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &windows.Overlapped{})
	if errors.Is(err, windows.ERROR_LOCK_VIOLATION) {
		return errUpdateBusy
	}
	return err
}

// Older updaters moved Setup out of the cache before launching it, and the
// current updater copies itself to update-helper.exe. Both can still be exiting
// when the new app starts. Try again on every launch, even after the upgrade
// marker has been consumed.
func cleanupInstallFiles(ctx context.Context) {
	paths := []string{
		filepath.Join(filepath.Dir(UpdateStageDir), Installer),
		filepath.Join(UpdateStageDir, helperName),
	}
	for attempt := 0; len(paths) > 0; attempt++ {
		var remaining []string
		for _, path := range paths {
			err := os.Remove(path)
			if err == nil || errors.Is(err, os.ErrNotExist) {
				continue
			}
			if attempt == 10 || !(errors.Is(err, windows.ERROR_SHARING_VIOLATION) || errors.Is(err, os.ErrPermission)) {
				slog.Warn("remove previous installer file", "path", path, "error", err)
				continue
			}
			remaining = append(remaining, path)
		}
		paths = remaining
		if len(paths) == 0 {
			return
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(5 * time.Second):
		}
	}
}

func DoPostUpgradeCleanup() error {
	return os.Remove(UpgradeMarkerFile)
}

func verifyDownload(bundle string) error {
	slog.Debug("verifying update", "bundle", bundle)

	if err := verifyWindowsInstallerSignature(bundle); err != nil {
		return fmt.Errorf("signature verification failed: %w", err)
	}
	return nil
}

func verifyWindowsInstallerSignature(filename string) error {
	filename16, err := windows.UTF16PtrFromString(filename)
	if err != nil {
		return err
	}

	data := &windows.WinTrustData{
		Size:             uint32(unsafe.Sizeof(windows.WinTrustData{})),
		UIChoice:         windows.WTD_UI_NONE,
		RevocationChecks: windows.WTD_REVOKE_WHOLECHAIN,
		UnionChoice:      windows.WTD_CHOICE_FILE,
		StateAction:      windows.WTD_STATEACTION_VERIFY,
		UIContext:        windows.WTD_UICONTEXT_INSTALL,
		FileOrCatalogOrBlobOrSgnrOrCert: unsafe.Pointer(&windows.WinTrustFileInfo{
			Size:     uint32(unsafe.Sizeof(windows.WinTrustFileInfo{})),
			FilePath: filename16,
		}),
	}

	verifyErr := windows.WinVerifyTrustEx(windows.InvalidHWND, &windows.WINTRUST_ACTION_GENERIC_VERIFY_V2, data)
	data.StateAction = windows.WTD_STATEACTION_CLOSE
	closeErr := windows.WinVerifyTrustEx(windows.InvalidHWND, &windows.WINTRUST_ACTION_GENERIC_VERIFY_V2, data)
	if verifyErr != nil {
		if isTransientWindowsVerifyError(verifyErr) {
			return fmt.Errorf("%w: %w", errTransientVerify, verifyErr)
		}
		return verifyErr
	}
	if closeErr != nil {
		return fmt.Errorf("close WinVerifyTrust state: %w", closeErr)
	}

	subject, err := windowsInstallerSignerSubject(filename)
	if err != nil {
		return err
	}
	slog.Debug("verified update signature", "subject", subject)
	return nil
}

func isTransientWindowsVerifyError(err error) bool {
	const (
		cryptENoRevocationCheck = syscall.Errno(0x80092012)
		cryptERevocationOffline = syscall.Errno(0x80092013)
		certERevocationFailure  = syscall.Errno(0x800B010E)
	)
	return errors.Is(err, cryptENoRevocationCheck) ||
		errors.Is(err, cryptERevocationOffline) ||
		errors.Is(err, certERevocationFailure) ||
		errors.Is(err, windows.ERROR_SHARING_VIOLATION) ||
		errors.Is(err, windows.ERROR_LOCK_VIOLATION)
}

func windowsInstallerSignerSubject(filename string) (string, error) {
	filename16, err := windows.UTF16PtrFromString(filename)
	if err != nil {
		return "", err
	}

	var certStore windows.Handle
	var msg windows.Handle
	if err := windows.CryptQueryObject(
		windows.CERT_QUERY_OBJECT_FILE,
		unsafe.Pointer(filename16),
		windows.CERT_QUERY_CONTENT_FLAG_PKCS7_SIGNED_EMBED,
		windows.CERT_QUERY_FORMAT_FLAG_BINARY,
		0,
		nil,
		nil,
		nil,
		&certStore,
		&msg,
		nil,
	); err != nil {
		return "", err
	}
	defer windows.CertCloseStore(certStore, 0) //nolint:errcheck
	defer cryptMsgClose(msg)                   //nolint:errcheck

	var signerInfoSize uint32
	if err := cryptMsgGetParam(msg, cmsgSignerInfoParam, 0, nil, &signerInfoSize); err != nil {
		return "", err
	}
	if signerInfoSize == 0 {
		return "", fmt.Errorf("missing signer info")
	}

	signerInfoBuf := make([]byte, signerInfoSize)
	if err := cryptMsgGetParam(msg, cmsgSignerInfoParam, 0, unsafe.Pointer(&signerInfoBuf[0]), &signerInfoSize); err != nil {
		return "", err
	}
	signerInfo := (*cmsgSignerInfo)(unsafe.Pointer(&signerInfoBuf[0]))
	certInfo := windows.CertInfo{
		Issuer:       signerInfo.Issuer,
		SerialNumber: signerInfo.SerialNumber,
	}

	cert, err := windows.CertFindCertificateInStore(
		certStore,
		windows.X509_ASN_ENCODING|windows.PKCS_7_ASN_ENCODING,
		0,
		windows.CERT_FIND_SUBJECT_CERT,
		unsafe.Pointer(&certInfo),
		nil,
	)
	if err != nil {
		return "", err
	}
	defer windows.CertFreeCertificateContext(cert) //nolint:errcheck

	parsed, err := x509.ParseCertificate(unsafe.Slice(cert.EncodedCert, cert.Length))
	if err != nil {
		return "", err
	}

	for _, org := range parsed.Subject.Organization {
		if org == "Ollama Inc." {
			return parsed.Subject.String(), nil
		}
	}
	return "", fmt.Errorf("unexpected signer: %s", parsed.Subject.String())
}

func cryptMsgGetParam(msg windows.Handle, paramType, index uint32, data unsafe.Pointer, size *uint32) error {
	r1, _, e1 := procCryptMsgGetParam.Call(
		uintptr(msg),
		uintptr(paramType),
		uintptr(index),
		uintptr(data),
		uintptr(unsafe.Pointer(size)),
	)
	if r1 == 0 {
		if e1 != syscall.Errno(0) {
			return e1
		}
		return syscall.EINVAL
	}
	return nil
}

func cryptMsgClose(msg windows.Handle) error {
	r1, _, e1 := procCryptMsgClose.Call(uintptr(msg))
	if r1 == 0 {
		if e1 != syscall.Errno(0) {
			return e1
		}
		return syscall.EINVAL
	}
	return nil
}
