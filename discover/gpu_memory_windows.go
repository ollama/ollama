package discover

import (
	"errors"
	"fmt"
	"math"
	"math/bits"
	"syscall"
	"unsafe"

	"github.com/ollama/ollama/ml"
	"golang.org/x/sys/windows"
)

// DXGI 1.4 COM methods used below: IUnknown::Release (2),
// IDXGIFactory4::EnumAdapterByLuid (26), IDXGIAdapter3::QueryVideoMemoryInfo (14).
type dxgiFactory struct{ vtable *[28]uintptr }

type dxgiAdapter struct{ vtable *[18]uintptr }

type windowsGPUMemory struct {
	device  ml.DeviceInfo
	dxgi    *windows.DLL
	adapter *dxgiAdapter
	node    uint32
}

func newGPUMemoryMonitor(device ml.DeviceID) (gpuMemoryReader, error) {
	if device.Library != "CUDA" {
		return nil, fmt.Errorf("%w: GPU memory monitoring for %s", errors.ErrUnsupported, device.Library)
	}
	devices, err := probeCUDADriverWindows()
	if err != nil {
		return nil, err
	}
	info, err := cudaMemoryDevice(devices, device)
	if err != nil {
		return nil, err
	}
	cuda, err := loadDLLFromSystem32("nvcuda.dll")
	if err != nil {
		return nil, err
	}
	defer cuda.Release()
	initialize, err := findProc(cuda, "cuInit")
	if err != nil {
		return nil, err
	}
	if result, _, _ := initialize.Call(0); result != cuSuccessWindows {
		return nil, fmt.Errorf("cuInit: %d", result)
	}
	getDevice, err := findProc(cuda, "cuDeviceGet")
	if err != nil {
		return nil, err
	}
	getLUID, err := findProc(cuda, "cuDeviceGetLuid")
	if err != nil {
		return nil, err
	}
	var selected int32
	if result, _, _ := getDevice.Call(uintptr(unsafe.Pointer(&selected)), uintptr(devices[0].Index)); result != cuSuccessWindows {
		return nil, fmt.Errorf("cuDeviceGet: %d", result)
	}
	var luid uint64
	var nodes uint32
	if result, _, _ := getLUID.Call(uintptr(unsafe.Pointer(&luid)), uintptr(unsafe.Pointer(&nodes)), uintptr(selected)); result != cuSuccessWindows {
		return nil, fmt.Errorf("cuDeviceGetLuid: %d", result)
	}
	if nodes == 0 || nodes&(nodes-1) != 0 {
		return nil, fmt.Errorf("CUDA device has no unique WDDM node: %#x", nodes)
	}
	m := &windowsGPUMemory{device: info, node: uint32(bits.TrailingZeros32(nodes))}
	m.dxgi, err = loadDLLFromSystem32("dxgi.dll")
	if err != nil {
		return nil, err
	}
	ok := false
	defer func() {
		if !ok {
			m.Close()
		}
	}()
	createFactory, err := findProc(m.dxgi, "CreateDXGIFactory1")
	if err != nil {
		return nil, err
	}
	factoryID, err := windows.GUIDFromString("{1BC6EA02-EF36-464F-BF0C-21CA39E5168A}")
	if err != nil {
		return nil, err
	}
	adapterID, err := windows.GUIDFromString("{645967A4-1392-4310-A798-8053CE3E93FD}")
	if err != nil {
		return nil, err
	}
	var factory *dxgiFactory
	result, _, _ := createFactory.Call(uintptr(unsafe.Pointer(&factoryID)), uintptr(unsafe.Pointer(&factory)))
	if int32(result) < 0 {
		return nil, fmt.Errorf("CreateDXGIFactory1: HRESULT %#x", uint32(result))
	}
	defer syscall.SyscallN(factory.vtable[2], uintptr(unsafe.Pointer(factory)))
	// LUID is passed by value (eight bytes) on supported Windows architectures.
	result, _, _ = syscall.SyscallN(factory.vtable[26], uintptr(unsafe.Pointer(factory)), uintptr(luid),
		uintptr(unsafe.Pointer(&adapterID)), uintptr(unsafe.Pointer(&m.adapter)))
	if int32(result) < 0 {
		return nil, fmt.Errorf("EnumAdapterByLuid: HRESULT %#x", uint32(result))
	}
	ok = true
	return m, nil
}

func (m *windowsGPUMemory) Read() (ml.DeviceInfo, error) {
	// DXGI_QUERY_VIDEO_MEMORY_INFO includes two reservation fields that are
	// neither additional free memory nor part of the process's current usage.
	var info struct{ budget, usage, availableReservation, reservation uint64 }
	result, _, _ := syscall.SyscallN(m.adapter.vtable[14], uintptr(unsafe.Pointer(m.adapter)),
		uintptr(m.node), 0 /* DXGI_MEMORY_SEGMENT_GROUP_LOCAL */, uintptr(unsafe.Pointer(&info)))
	if int32(result) < 0 {
		return ml.DeviceInfo{}, fmt.Errorf("QueryVideoMemoryInfo: HRESULT %#x", uint32(result))
	}
	if info.budget > math.MaxInt64 || info.usage > math.MaxInt64 {
		return ml.DeviceInfo{}, fmt.Errorf("GPU memory budget exceeds signed byte range")
	}
	device := m.device
	device.MemoryBudget = &ml.DeviceMemoryBudget{
		Limit: int64(info.budget), Used: int64(info.usage),
	}
	return device, nil
}

func (m *windowsGPUMemory) Close() {
	if m.adapter != nil {
		syscall.SyscallN(m.adapter.vtable[2], uintptr(unsafe.Pointer(m.adapter)))
		m.adapter = nil
	}
	if m.dxgi != nil {
		m.dxgi.Release()
		m.dxgi = nil
	}
}
