package discover

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/ml"
)

func TestFilterOldCUDADriver(t *testing.T) {
	const (
		linux   = `{"major":12,"minor":8,"architectures":["52-virtual","60-real","61-real","75-real"]}`
		windows = `{"major":12,"minor":8,"architectures":["52-virtual","60-virtual","61-virtual","75-real"]}`
	)

	all := []string{"52", "60", "61", "75", "Vulkan"}
	tests := []struct {
		name       string
		runtimeLib string
		build      string
		driver     int
		wantIDs    []string
	}{
		{
			name:       "Linux before fatbin compression support",
			runtimeLib: "libcudart.so.12.8.90",
			build:      linux,
			driver:     535,
			wantIDs:    []string{"Vulkan"},
		},
		{
			name:       "Linux Pascal has machine code",
			runtimeLib: "libcudart.so.12.8.90",
			build:      linux,
			driver:     550,
			wantIDs:    []string{"60", "61", "75", "Vulkan"},
		},
		{
			name:       "Windows major-only DLL name before fatbin compression support",
			runtimeLib: "cudart64_12.dll",
			build:      windows,
			driver:     535,
			wantIDs:    []string{"Vulkan"},
		},
		{
			name:       "Windows Pascal and Maxwell require JIT",
			runtimeLib: "cudart64_12.dll",
			build:      windows,
			driver:     565,
			wantIDs:    []string{"75", "Vulkan"},
		},
		{
			name:       "Windows driver with PTX support",
			runtimeLib: "cudart64_12.dll",
			build:      windows,
			driver:     570,
			wantIDs:    all,
		},
		{
			name:       "custom Linux build only needs JIT for 61",
			runtimeLib: "libcudart.so.12.8.90",
			build:      `{"major":12,"minor":8,"architectures":["52-real","60","61-virtual","75-real"]}`,
			driver:     565,
			wantIDs:    []string{"52", "60", "75", "Vulkan"},
		},
		{
			name:       "older Windows toolkit",
			runtimeLib: "cudart64_12.dll",
			build:      `{"major":12,"minor":2,"architectures":["52-virtual","60-virtual","61-virtual","75"]}`,
			driver:     535,
			wantIDs:    all,
		},
		{
			name:       "legacy package without build information",
			runtimeLib: "libcudart.so.12.8.90",
			driver:     565,
			wantIDs:    []string{"75", "Vulkan"},
		},
		{
			name:       "source build with older CUDA runtime",
			runtimeLib: "libcudart.so.12.2.140",
			driver:     535,
			wantIDs:    all,
		},
		{
			name:       "legacy Windows package without build information before fatbin compression support",
			runtimeLib: "cudart64_12.dll",
			driver:     535,
			wantIDs:    []string{"Vulkan"},
		},
		{
			name:       "legacy Windows package without build information before PTX support",
			runtimeLib: "cudart64_12.dll",
			driver:     560,
			wantIDs:    []string{"75", "Vulkan"},
		},
		{
			name:       "unknown driver",
			runtimeLib: "libcudart.so.12.8.90",
			build:      linux,
			wantIDs:    all,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			base := t.TempDir()
			dir := filepath.Join(base, "cuda_v12")
			if err := os.Mkdir(dir, 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, tt.runtimeLib), nil, 0o644); err != nil {
				t.Fatal(err)
			}
			if tt.build != "" {
				if err := os.WriteFile(filepath.Join(dir, "cuda.json"), []byte(tt.build), 0o644); err != nil {
					t.Fatal(err)
				}
			}

			devices := []ml.DeviceInfo{
				{DeviceID: ml.DeviceID{ID: "52", Library: "CUDA"}, ComputeMajor: 5, ComputeMinor: 2},
				{DeviceID: ml.DeviceID{ID: "60", Library: "CUDA"}, ComputeMajor: 6, ComputeMinor: 0},
				{DeviceID: ml.DeviceID{ID: "61", Library: "CUDA"}, ComputeMajor: 6, ComputeMinor: 1},
				{DeviceID: ml.DeviceID{ID: "75", Library: "CUDA"}, ComputeMajor: 7, ComputeMinor: 5},
				{DeviceID: ml.DeviceID{ID: "Vulkan", Library: "Vulkan"}},
			}
			for i := range devices {
				if devices[i].Library == "CUDA" {
					devices[i].LibraryPath = []string{base, dir}
					devices[i].NVIDIADriverMajor = tt.driver
				}
			}

			var got []string
			for _, dev := range filterOldCUDADriver(context.Background(), devices) {
				got = append(got, dev.ID)
			}
			if !slices.Equal(got, tt.wantIDs) {
				t.Fatalf("got %v, want %v", got, tt.wantIDs)
			}
		})
	}
}
