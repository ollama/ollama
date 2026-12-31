//go:build windows

package main

import (
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/registry"
)

// WebView2 is made of COM objects, called here straight from Go. An object
// is a pointer to a table of its methods, which are called by their index.
// The indexes and IDs are from Microsoft's WebView2.h, and don't change once
// published: what's new comes as another interface, asked for by its ID,
// which an older WebView2 doesn't have.

// createEnvironment starts WebView2, keeping its data in the folder
// userData. It calls done on this thread, with an HRESULT and the
// environment.
//
// Microsoft has apps ship a WebView2Loader.dll for this. All that does is
// find the WebView2 Runtime and call it, as github.com/jchv/OpenWebView2Loader
// shows, so the app does the same.
func createEnvironment(userData string, done func(hr uintptr, env unsafe.Pointer)) error {
	dir, err := windows.UTF16PtrFromString(userData)
	if err != nil {
		return err
	}
	dll, err := webviewRuntime()
	if err != nil {
		return err
	}
	create, err := dll.FindProc("CreateWebViewEnvironmentWithOptionsInternal")
	if err != nil {
		return err
	}
	h := newHandler(iidEnvironmentCompleted, done)
	defer h.release()
	const checkRunning, installed, noOptions = 1, 0, 0
	r, _, _ := create.Call(checkRunning, installed, uintptr(unsafe.Pointer(dir)), noOptions, uintptr(unsafe.Pointer(h)))
	if hr := int32(r); hr < 0 {
		return hresultError(hr)
	}
	return nil
}

// webviewRuntime loads the WebView2 Runtime, which is installed for everyone
// or only for this person.
func webviewRuntime() (*windows.DLL, error) {
	const key = `Software\Microsoft\EdgeUpdate\ClientState\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}`
	arch := runtime.GOARCH
	if arch == "amd64" {
		arch = "x64"
	}
	err := errors.New("the WebView2 Runtime isn't installed")
	for _, root := range []registry.Key{registry.LOCAL_MACHINE, registry.CURRENT_USER} {
		k, openErr := registry.OpenKey(root, key, registry.QUERY_VALUE|registry.WOW64_32KEY)
		if openErr != nil {
			continue
		}
		dir, _, _ := k.GetStringValue("EBWebView")
		k.Close()
		if !filepath.IsAbs(dir) {
			continue
		}
		dll, loadErr := windows.LoadDLL(filepath.Join(dir, "EBWebView", arch, "EmbeddedBrowserWebView.dll"))
		if loadErr == nil {
			return dll, nil
		}
		err = loadErr
	}
	return nil, err
}

// handler is a COM object of ours, for WebView2 to call back.
type handler struct {
	methods *[4]uintptr // first, where COM looks for it
	iid     windows.GUID
	refs    atomic.Int32
	invoke  func(a uintptr, b unsafe.Pointer)
}

// handlers are those WebView2 may still call. It has only their addresses,
// which don't keep them from the garbage collector.
var handlers sync.Map

var handlerMethods = sync.OnceValue(func() *[4]uintptr {
	return &[4]uintptr{
		windows.NewCallback((*handler).queryInterface),
		windows.NewCallback((*handler).addRef),
		windows.NewCallback((*handler).release),
		windows.NewCallback((*handler).call),
	}
})

// newHandler returns a handler that calls f with either an HRESULT and what
// was made, or an event's sender and arguments. Release it once WebView2 has
// it.
func newHandler(iid windows.GUID, f func(a uintptr, b unsafe.Pointer)) *handler {
	h := &handler{methods: handlerMethods(), iid: iid, invoke: f}
	h.refs.Store(1)
	handlers.Store(h, nil)
	return h
}

func (h *handler) queryInterface(iid *windows.GUID, out *uintptr) uintptr {
	if *iid != h.iid && *iid != iidUnknown {
		*out = 0
		return uintptr(windows.E_NOINTERFACE)
	}
	h.addRef()
	*out = uintptr(unsafe.Pointer(h))
	return 0
}

func (h *handler) addRef() uintptr {
	return uintptr(h.refs.Add(1))
}

func (h *handler) release() uintptr {
	n := h.refs.Add(-1)
	if n == 0 {
		handlers.Delete(h)
	}
	return uintptr(n)
}

func (h *handler) call(a uintptr, b unsafe.Pointer) uintptr {
	runSafely("WebView2 handler", func() { h.invoke(a, b) })
	return 0 // S_OK
}

// comCall calls the method at index of obj and returns its HRESULT.
//
//go:uintptrescapes
func comCall(obj unsafe.Pointer, index int, args ...uintptr) int32 {
	methods := *(*unsafe.Pointer)(obj)
	fn := *(*uintptr)(unsafe.Add(methods, uintptr(index)*unsafe.Sizeof(uintptr(0))))
	r, _, _ := syscall.SyscallN(fn, append([]uintptr{uintptr(obj)}, args...)...)
	return int32(r)
}

// comCallFloat calls a method that takes a float64. Go only promises to pass
// one to Windows on amd64, so for arm64 Windows makes the call.
func comCallFloat(obj unsafe.Pointer, index int, f float64) int32 {
	const stdcall, vtI4, vtR8 = 4, 3, 5
	type variant struct {
		kind  uint16
		value uint64
		_     uint64
	}
	kind, arg := uint16(vtR8), &variant{kind: vtR8, value: math.Float64bits(f)}
	var result variant
	r, _, _ := procDispCallFunc.Call(
		uintptr(obj), uintptr(index)*unsafe.Sizeof(uintptr(0)), stdcall, vtI4,
		1, uintptr(unsafe.Pointer(&kind)), uintptr(unsafe.Pointer(&arg)), uintptr(unsafe.Pointer(&result)),
	)
	if hr := int32(r); hr < 0 {
		return hr
	}
	return int32(result.value)
}

func comAddRef(obj unsafe.Pointer)  { comCall(obj, 1) }
func comRelease(obj unsafe.Pointer) { comCall(obj, 2) }

// comQuery returns obj's interface iid, or nil. Release it.
func comQuery(obj unsafe.Pointer, iid windows.GUID) unsafe.Pointer {
	var out unsafe.Pointer
	if comCall(obj, 0, uintptr(unsafe.Pointer(&iid)), uintptr(unsafe.Pointer(&out))) < 0 {
		return nil
	}
	return out
}

// comObject calls a getter that returns an object, or nil. Release it.
func comObject(obj unsafe.Pointer, index int) unsafe.Pointer {
	var out unsafe.Pointer
	if comCall(obj, index, uintptr(unsafe.Pointer(&out))) < 0 {
		return nil
	}
	return out
}

// comString calls a getter that returns a string.
func comString(obj unsafe.Pointer, index int) (string, bool) {
	var p *uint16
	if comCall(obj, index, uintptr(unsafe.Pointer(&p))) < 0 || p == nil {
		return "", false
	}
	defer windows.CoTaskMemFree(unsafe.Pointer(p))
	return windows.UTF16PtrToString(p), true
}

// comBool is a BOOL argument.
func comBool(b bool) uintptr {
	if b {
		return 1
	}
	return 0
}

// webResponse makes a response to one of the page's requests. Release it.
func webResponse(env unsafe.Pointer, status int, reason, headers string, body []byte) (unsafe.Pointer, error) {
	var stream uintptr
	if len(body) > 0 {
		stream, _, _ = procSHCreateMemStream.Call(uintptr(unsafe.Pointer(&body[0])), uintptr(len(body)))
		if stream == 0 {
			return nil, errors.New("SHCreateMemStream failed")
		}
		defer comRelease(unsafe.Pointer(pointerAt[byte](stream)))
	}
	r, err := windows.UTF16PtrFromString(reason)
	if err != nil {
		return nil, err
	}
	h, err := windows.UTF16PtrFromString(headers)
	if err != nil {
		return nil, err
	}
	var resp unsafe.Pointer
	if hr := comCall(env, envCreateWebResourceResponse, stream, uintptr(status), uintptr(unsafe.Pointer(r)), uintptr(unsafe.Pointer(h)), uintptr(unsafe.Pointer(&resp))); hr < 0 {
		return nil, hresultError(hr)
	}
	return resp, nil
}

func hresultError(hr int32) error {
	return fmt.Errorf("HRESULT %#08x: %w", uint32(hr), syscall.Errno(uint32(hr)))
}

func guid(s string) windows.GUID {
	id, err := windows.GUIDFromString(s)
	if err != nil {
		panic(err)
	}
	return id
}

var (
	iidUnknown = guid("{00000000-0000-0000-c000-000000000046}")

	iidWebView11   = guid("{0be78e56-c193-4051-b943-23b460c08bdb}") // ICoreWebView2_11
	iidWebView13   = guid("{f75f09a8-667e-4983-88d6-c8773f315e84}")
	iidController2 = guid("{c979903e-d4ca-4228-92eb-47ee3fa96eab}")
	iidSettings    = guid("{e562e4f0-d7fa-43ac-8d71-c05150499f00}")
	iidSettings3   = guid("{fdb5ab74-af33-4854-84f0-0a631deb5eba}")
	iidSettings4   = guid("{cb56846c-4168-4d53-b04f-03b6d6796ff2}")
	iidSettings6   = guid("{11cb3acd-9bc8-43b8-83bf-f40753714f87}")

	// Handlers.
	iidEnvironmentCompleted = guid("{4e8a3389-c9d8-4bd2-b6b5-124fee6cc14d}")
	iidControllerCompleted  = guid("{6c4819f3-c9b7-4260-8127-c9f5bde7f68c}")
	iidNavigationStarting   = guid("{9adbe429-f36d-432b-9ddc-f8881fbd76e3}")
	iidNavigationCompleted  = guid("{d33a35bf-1c49-4f98-93ab-006e0533fe1c}")
	iidProcessFailed        = guid("{79e0aea4-990b-42d9-aa1d-0fcc2e5bc7f1}")
	iidWebMessageReceived   = guid("{57213f19-00e6-49fa-8e07-898ea01ecbd2}")
	iidNewWindowRequested   = guid("{d4c185fe-c81c-4989-97af-2d3fa7ab5651}")
	iidWebResourceRequested = guid("{ab00b74c-15f1-4646-80e8-e76341d25d71}")
	iidContextMenuRequested = guid("{04d3fe1d-ab87-42fb-a898-da241d35b63c}")
)

// The methods' indexes, by interface. Every interface starts with IUnknown's
// QueryInterface, AddRef and Release.
const (
	envCreateController          = 3 // ICoreWebView2Environment
	envCreateWebResourceResponse = 4

	controllerPutIsVisible                      = 4 // ICoreWebView2Controller
	controllerPutBounds                         = 6
	controllerGetZoomFactor                     = 7
	controllerPutZoomFactor                     = 8
	controllerMoveFocus                         = 12
	controllerNotifyParentWindowPositionChanged = 23
	controllerClose                             = 24
	controllerGetWebView                        = 25
	controller2PutDefaultBackgroundColor        = 27

	webviewGetSettings                   = 3 // ICoreWebView2
	webviewNavigate                      = 5
	webviewAddNavigationStarting         = 7
	webviewAddNavigationCompleted        = 15
	webviewAddProcessFailed              = 25
	webviewReload                        = 31
	webviewPostWebMessageAsJSON          = 32
	webviewAddWebMessageReceived         = 34
	webviewAddNewWindowRequested         = 44
	webviewAddWebResourceRequested       = 55
	webviewAddWebResourceRequestedFilter = 57
	webview11AddContextMenuRequested     = 100
	webview13GetProfile                  = 105

	settingsPutIsStatusBarEnabled                = 10 // ICoreWebView2Settings
	settingsPutAreDevToolsEnabled                = 12
	settingsPutIsZoomControlEnabled              = 18
	settings3PutAreBrowserAcceleratorKeysEnabled = 24
	settings4PutIsPasswordAutosaveEnabled        = 26
	settings4PutIsGeneralAutofillEnabled         = 28
	settings6PutIsSwipeNavigationEnabled         = 32

	profilePutPreferredColorScheme = 9 // ICoreWebView2Profile

	// What handlers are given.
	messageArgsGetSource           = 3 // ICoreWebView2WebMessageReceivedEventArgs
	messageArgsGetWebMessageAsJSON = 4

	resourceArgsGetRequest  = 3 // ICoreWebView2WebResourceRequestedEventArgs
	resourceArgsPutResponse = 5
	requestGetURI           = 3 // ICoreWebView2WebResourceRequest

	failedArgsGetKind       = 3 // ICoreWebView2ProcessFailedEventArgs
	failedBrowserExited     = 0
	failedRendererExited    = 1
	navigationArgsGetURI    = 3 // ICoreWebView2NavigationStartingEventArgs
	navigationArgsPutCancel = 8

	newWindowArgsGetURI     = 3 // ICoreWebView2NewWindowRequestedEventArgs
	newWindowArgsPutHandled = 6

	menuArgsGetMenuItems        = 3 // ICoreWebView2ContextMenuRequestedEventArgs
	menuArgsPutHandled          = 8
	menuItemsGetCount           = 3 // ICoreWebView2ContextMenuItemCollection
	menuItemsGetValueAtIndex    = 4
	menuItemsRemoveValueAtIndex = 5
	menuItemGetName             = 3 // ICoreWebView2ContextMenuItem
	menuItemGetKind             = 8
	menuItemKindSeparator       = 3
)

var (
	procSHCreateMemStream = windows.NewLazySystemDLL("shlwapi.dll").NewProc("SHCreateMemStream")
	procDispCallFunc      = windows.NewLazySystemDLL("oleaut32.dll").NewProc("DispCallFunc")
)
