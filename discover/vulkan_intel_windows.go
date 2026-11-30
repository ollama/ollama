//go:build windows

package discover

import (
	"errors"
	"fmt"
	"syscall"
	"unsafe"

	"github.com/ollama/ollama/llm"
	"golang.org/x/sys/windows"
)

const vkExtensionPropertiesByteCount = 260 // char[256] + uint32

type vkApplicationInfo struct {
	SType              uint32
	PNext              uintptr
	PApplicationName   uintptr
	ApplicationVersion uint32
	PEngineName        uintptr
	EngineVersion      uint32
	APIVersion         uint32
}

// Nested structures live in one allocation so pointers between them stay valid
// for the duration of the Vulkan call.
type intelVulkanInstanceInfo struct {
	create vkInstanceCreateInfo
	app    vkApplicationInfo
}

type vkPhysicalDeviceProperties2 struct {
	SType      uint32
	PNext      uintptr
	Properties [vkPhysicalDevicePropertiesByteCount]byte
}

type vkPhysicalDeviceInfoPropertiesINTEL struct {
	SType                   uint32
	PNext                   uintptr
	DeviceIPVersionArch     uint32
	DeviceIPVersionRelease  uint32
	DeviceIPVersionRevision uint32
}

type vkPhysicalDevicePCIBusInfoPropertiesEXT struct {
	SType       uint32
	PNext       uintptr
	PCIDomain   uint32
	PCIBus      uint32
	PCIDevice   uint32
	PCIFunction uint32
}

type intelVulkanPropertiesQuery struct {
	props2 vkPhysicalDeviceProperties2
	intel  vkPhysicalDeviceInfoPropertiesINTEL
	pci    vkPhysicalDevicePCIBusInfoPropertiesEXT
}

func probeIntelVulkanDevices(libDirs []string) ([]intelVulkanDevice, error) {
	vulkanPath, err := llm.WindowsVulkanRuntimeDLLPath(libDirs)
	if err != nil {
		return nil, err
	}
	vulkanDLL, err := loadDLLFromPath(vulkanPath)
	if err != nil {
		return nil, err
	}
	getInstanceProcAddr, err := findProc(vulkanDLL, "vkGetInstanceProcAddr")
	if err != nil {
		return nil, fmt.Errorf("vkGetInstanceProcAddr unavailable: %w", err)
	}

	// Loaders older than Vulkan 1.1 lack vkEnumerateInstanceVersion and vkGetPhysicalDeviceProperties2.
	enumerateInstanceVersion := vkProcAddr(getInstanceProcAddr, 0, "vkEnumerateInstanceVersion")
	if enumerateInstanceVersion == 0 {
		return nil, errors.New("vulkan loader older than 1.1")
	}
	var loaderVersion uint32
	if result, _, _ := syscall.SyscallN(enumerateInstanceVersion, uintptr(unsafe.Pointer(&loaderVersion))); int32(result) != vkSuccess {
		return nil, fmt.Errorf("vkEnumerateInstanceVersion failed: result=%d", int32(result))
	}
	if loaderVersion < vkAPIVersion11 {
		return nil, fmt.Errorf("vulkan loader version %#x older than 1.1", loaderVersion)
	}

	createInstance := vkProcAddr(getInstanceProcAddr, 0, "vkCreateInstance")
	if createInstance == 0 {
		return nil, errors.New("vkCreateInstance unavailable")
	}

	info := &intelVulkanInstanceInfo{}
	info.app = vkApplicationInfo{SType: vkStructureTypeApplicationInfo, APIVersion: vkAPIVersion11}
	info.create = vkInstanceCreateInfo{
		SType:            vkStructureTypeInstanceCreateInfo,
		PApplicationInfo: uintptr(unsafe.Pointer(&info.app)),
	}
	var instance uintptr
	if result, _, _ := syscall.SyscallN(createInstance, uintptr(unsafe.Pointer(&info.create)), 0, uintptr(unsafe.Pointer(&instance))); int32(result) != vkSuccess || instance == 0 {
		return nil, fmt.Errorf("vkCreateInstance failed: result=%d", int32(result))
	}

	destroyInstance := vkProcAddr(getInstanceProcAddr, instance, "vkDestroyInstance")
	if destroyInstance == 0 {
		return nil, errors.New("vkDestroyInstance unavailable")
	}
	defer syscall.SyscallN(destroyInstance, instance, 0)

	procs := map[string]uintptr{}
	for _, name := range []string{
		"vkEnumeratePhysicalDevices",
		"vkGetPhysicalDeviceProperties",
		"vkGetPhysicalDeviceProperties2",
		"vkEnumerateDeviceExtensionProperties",
	} {
		proc := vkProcAddr(getInstanceProcAddr, instance, name)
		if proc == 0 {
			return nil, fmt.Errorf("%s unavailable", name)
		}
		procs[name] = proc
	}

	var count uint32
	if result, _, _ := syscall.SyscallN(procs["vkEnumeratePhysicalDevices"], instance, uintptr(unsafe.Pointer(&count)), 0); int32(result) != vkSuccess {
		return nil, fmt.Errorf("vkEnumeratePhysicalDevices count failed: result=%d", int32(result))
	}
	if count == 0 {
		return nil, nil
	}
	physicalDevices := make([]uintptr, int(count))
	if result, _, _ := syscall.SyscallN(procs["vkEnumeratePhysicalDevices"], instance, uintptr(unsafe.Pointer(&count)), uintptr(unsafe.Pointer(&physicalDevices[0]))); int32(result) < vkSuccess {
		return nil, fmt.Errorf("vkEnumeratePhysicalDevices failed: result=%d", int32(result))
	}

	var devices []intelVulkanDevice
	for _, physicalDevice := range physicalDevices[:int(count)] {
		properties := make([]byte, vkPhysicalDevicePropertiesByteCount)
		syscall.SyscallN(procs["vkGetPhysicalDeviceProperties"], physicalDevice, uintptr(unsafe.Pointer(&properties[0])))
		apiVersion := *(*uint32)(unsafe.Pointer(&properties[0]))
		vendorID := *(*uint32)(unsafe.Pointer(&properties[8]))
		deviceType := *(*uint32)(unsafe.Pointer(&properties[16]))
		if vendorID != intelVendorID || apiVersion < vkAPIVersion11 {
			continue
		}

		device := intelVulkanDevice{
			Name:       nulTerminatedString(properties[20 : 20+vkMaxPhysicalDeviceNameSize]),
			Integrated: deviceType == vkPhysicalDeviceTypeIntegratedGPU,
		}

		extensions := windowsVulkanDeviceExtensions(procs["vkEnumerateDeviceExtensionProperties"], physicalDevice)
		hasIntelInfo := extensions[vkIntelDeviceInfoExtensionName]
		hasPCIBusInfo := extensions[vkEXTPCIBusInfoExtensionName]

		q := &intelVulkanPropertiesQuery{}
		q.props2.SType = vkStructureTypePhysicalDeviceProperties2
		q.intel.SType = vkStructureTypePhysicalDeviceInfoPropertiesINTEL
		q.pci.SType = vkStructureTypePhysicalDevicePCIBusInfoEXT
		next := &q.props2.PNext
		if hasIntelInfo {
			*next = uintptr(unsafe.Pointer(&q.intel))
			next = &q.intel.PNext
		}
		if hasPCIBusInfo {
			*next = uintptr(unsafe.Pointer(&q.pci))
		}
		syscall.SyscallN(procs["vkGetPhysicalDeviceProperties2"], physicalDevice, uintptr(unsafe.Pointer(&q.props2)))

		if hasIntelInfo {
			device.IPVersion = packIntelIPVersion(q.intel.DeviceIPVersionArch, q.intel.DeviceIPVersionRelease, q.intel.DeviceIPVersionRevision)
		}
		if hasPCIBusInfo {
			device.PCIID = vulkanPCIBusID(q.pci.PCIDomain, q.pci.PCIBus, q.pci.PCIDevice, q.pci.PCIFunction)
		}
		devices = append(devices, device)
	}

	return devices, nil
}

func vkProcAddr(getInstanceProcAddr *windows.Proc, instance uintptr, name string) uintptr {
	cname, err := windows.BytePtrFromString(name)
	if err != nil {
		return 0
	}
	addr, _, _ := getInstanceProcAddr.Call(instance, uintptr(unsafe.Pointer(cname)))
	return addr
}

func windowsVulkanDeviceExtensions(enumerate, physicalDevice uintptr) map[string]bool {
	var count uint32
	if result, _, _ := syscall.SyscallN(enumerate, physicalDevice, 0, uintptr(unsafe.Pointer(&count)), 0); int32(result) != vkSuccess || count == 0 {
		return nil
	}
	buf := make([]byte, int(count)*vkExtensionPropertiesByteCount)
	if result, _, _ := syscall.SyscallN(enumerate, physicalDevice, 0, uintptr(unsafe.Pointer(&count)), uintptr(unsafe.Pointer(&buf[0]))); int32(result) < vkSuccess {
		return nil
	}

	extensions := make(map[string]bool, int(count))
	for i := range int(count) {
		offset := i * vkExtensionPropertiesByteCount
		extensions[nulTerminatedString(buf[offset:offset+256])] = true
	}
	return extensions
}
