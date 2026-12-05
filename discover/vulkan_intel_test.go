package discover

import (
	"runtime"
	"testing"

	"github.com/ollama/ollama/ml"
)

func TestIntelIPVersion(t *testing.T) {
	if got := packIntelIPVersion(12, 70, 0); got != intelIPVersionMTL {
		t.Fatalf("packIntelIPVersion(12, 70, 0) = %#x, want %#x", got, intelIPVersionMTL)
	}

	tests := []struct {
		arch, release, revision uint32
		want                    string
	}{
		{12, 70, 0, "12.70.0"},      // MTL_U_A0
		{12, 74, 4, "12.74.4"},      // ARL_H_B0
		{20, 4, 4, "20.4.4"},        // LNL_B0
		{35, 10, 4, "35.10.4"},      // NVL_P_B0
		{0, 0, 0, "unknown"},        // not reported
		{12, 256, 0, "unknown"},     // out of range
		{12, 70, 0x4000, "unknown"}, // out of range
	}
	for _, tt := range tests {
		if got := formatIntelIPVersion(packIntelIPVersion(tt.arch, tt.release, tt.revision)); got != tt.want {
			t.Errorf("IP version (%d, %d, %d) = %q, want %q", tt.arch, tt.release, tt.revision, got, tt.want)
		}
	}
}

func TestApplyIntelVulkanDeviceInfo(t *testing.T) {
	const lnl = 0x05010004

	t.Run("matches by PCI ID", func(t *testing.T) {
		devices := []nativeProbeDevice{
			{Library: "Vulkan", Description: "Intel(R) Arc(TM) 140V GPU (16GB)", DeviceID: "0000:00:02.0", Integrated: true},
		}
		applyIntelVulkanDeviceInfo(devices, []intelVulkanDevice{
			{Name: "Intel(R) Arc(TM) 140V GPU (16GB)", PCIID: "0000:00:02.0", IPVersion: lnl},
		})
		if devices[0].IntelIPVersion != lnl {
			t.Fatalf("IntelIPVersion = %#x, want %#x", devices[0].IntelIPVersion, lnl)
		}
	})

	t.Run("falls back to unique name match", func(t *testing.T) {
		devices := []nativeProbeDevice{
			{Library: "Vulkan", Description: "Intel(R) Arc(TM) 140V GPU (16GB)", Integrated: true},
		}
		applyIntelVulkanDeviceInfo(devices, []intelVulkanDevice{
			{Name: "Intel(R) Arc(TM) 140V GPU (16GB)", IPVersion: lnl},
		})
		if devices[0].IntelIPVersion != lnl {
			t.Fatalf("IntelIPVersion = %#x, want %#x", devices[0].IntelIPVersion, lnl)
		}
	})

	t.Run("mismatched PCI ID is not matched by name", func(t *testing.T) {
		devices := []nativeProbeDevice{
			{Library: "Vulkan", Description: "Intel(R) Graphics", DeviceID: "0000:00:02.0", Integrated: true},
		}
		applyIntelVulkanDeviceInfo(devices, []intelVulkanDevice{
			{Name: "Intel(R) Graphics", PCIID: "0000:03:00.0", IPVersion: lnl},
		})
		if devices[0].IntelIPVersion != 0 {
			t.Fatalf("IntelIPVersion = %#x, want 0", devices[0].IntelIPVersion)
		}
	})

	t.Run("ambiguous name match is skipped", func(t *testing.T) {
		devices := []nativeProbeDevice{
			{Library: "Vulkan", Description: "Intel(R) Graphics", Integrated: true},
		}
		applyIntelVulkanDeviceInfo(devices, []intelVulkanDevice{
			{Name: "Intel(R) Graphics", IPVersion: lnl},
			{Name: "Intel(R) Graphics", IPVersion: lnl},
		})
		if devices[0].IntelIPVersion != 0 {
			t.Fatalf("IntelIPVersion = %#x, want 0", devices[0].IntelIPVersion)
		}
	})

	t.Run("discrete and non-vulkan devices are ignored", func(t *testing.T) {
		devices := []nativeProbeDevice{
			{Library: "Vulkan", Description: "Intel(R) Arc(TM) B580 Graphics", DeviceID: "0000:03:00.0"},
			{Library: "CUDA", Description: "Intel(R) Graphics", DeviceID: "0000:00:02.0", Integrated: true},
		}
		applyIntelVulkanDeviceInfo(devices, []intelVulkanDevice{
			{Name: "Intel(R) Arc(TM) B580 Graphics", PCIID: "0000:03:00.0", IPVersion: lnl},
			{Name: "Intel(R) Graphics", PCIID: "0000:00:02.0", IPVersion: lnl},
		})
		for i, dev := range devices {
			if dev.IntelIPVersion != 0 {
				t.Fatalf("device %d IntelIPVersion = %#x, want 0", i, dev.IntelIPVersion)
			}
		}
	})
}

func TestIntelIGPUAllowedByDefault(t *testing.T) {
	lnl := ml.DeviceInfo{
		DeviceID:       ml.DeviceID{Library: "Vulkan", ID: "0"},
		Description:    "Intel(R) Arc(TM) 140V GPU (16GB)",
		Integrated:     true,
		IntelIPVersion: 0x05010004, // LNL_B0 20.4.4
	}
	with := func(f func(*ml.DeviceInfo)) ml.DeviceInfo {
		d := lnl
		f(&d)
		return d
	}

	tests := []struct {
		name        string
		device      ml.DeviceInfo
		hasDiscrete bool
		want        bool
	}{
		{"lunar lake", lnl, false, true},
		{"mtl baseline", with(func(d *ml.DeviceInfo) { d.IntelIPVersion = 0x03118000 }), false, true},
		{"arl-h", with(func(d *ml.DeviceInfo) { d.IntelIPVersion = 0x03128000 }), false, true},
		{"adl-n below baseline", with(func(d *ml.DeviceInfo) { d.IntelIPVersion = 0x03010000 }), false, false},
		{"pre-mtl revision", with(func(d *ml.DeviceInfo) { d.IntelIPVersion = 0x03117fff }), false, false},
		{"extension unavailable", with(func(d *ml.DeviceInfo) { d.IntelIPVersion = 0 }), false, false},
		{"discrete present", lnl, true, false},
		{"not integrated", with(func(d *ml.DeviceInfo) { d.Integrated = false }), false, false},
		{"not vulkan", with(func(d *ml.DeviceInfo) { d.Library = "CUDA" }), false, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := intelIGPUAllowedByDefault(tt.device, tt.hasDiscrete); got != tt.want {
				t.Fatalf("intelIGPUAllowedByDefault() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestFilterIntegratedGPUsIntelVulkan(t *testing.T) {
	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
		t.Skip("integrated GPU filtering is bypassed on Apple Silicon")
	}

	intel := ml.DeviceInfo{
		DeviceID:       ml.DeviceID{Library: "Vulkan", ID: "0"},
		Description:    "Intel(R) Arc(TM) 140V GPU (16GB)",
		Integrated:     true,
		IntelIPVersion: 0x05010004,
	}
	discrete := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Vulkan", ID: "1"}, Description: "Intel(R) Arc(TM) B580 Graphics"}

	t.Run("auto admits supported intel iGPU without dGPU", func(t *testing.T) {
		got := filterIntegratedGPUs([]ml.DeviceInfo{intel})
		assertDeviceIDs(t, got, []ml.DeviceID{intel.DeviceID})
	})

	t.Run("auto keeps dGPU only when present", func(t *testing.T) {
		got := filterIntegratedGPUs([]ml.DeviceInfo{intel, discrete})
		assertDeviceIDs(t, got, []ml.DeviceID{discrete.DeviceID})
	})

	t.Run("explicit false drops supported intel iGPU", func(t *testing.T) {
		t.Setenv("OLLAMA_IGPU_ENABLE", "false")
		got := filterIntegratedGPUs([]ml.DeviceInfo{intel})
		assertDeviceIDs(t, got, nil)
	})

	t.Run("explicit true admits iGPU alongside dGPU", func(t *testing.T) {
		t.Setenv("OLLAMA_IGPU_ENABLE", "true")
		got := filterIntegratedGPUs([]ml.DeviceInfo{intel, discrete})
		assertDeviceIDs(t, got, []ml.DeviceID{intel.DeviceID, discrete.DeviceID})
	})
}
