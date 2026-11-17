package discover

import (
	"errors"
	"testing"

	"github.com/ollama/ollama/ml"
)

func TestCUDAMemoryDeviceQualification(t *testing.T) {
	for _, tc := range []struct {
		name        string
		id          ml.DeviceID
		devices     []nativeProbeDevice
		ok          bool
		unsupported bool
	}{
		{"shared", ml.DeviceID{Library: "CUDA", ID: "0"}, []nativeProbeDevice{{Integrated: true, IntegratedKnown: true}}, true, false},
		{"unknown topology", ml.DeviceID{Library: "CUDA", ID: "0"}, []nativeProbeDevice{{}}, false, false},
		{"discrete", ml.DeviceID{Library: "CUDA", ID: "0"}, []nativeProbeDevice{{IntegratedKnown: true}}, false, true},
		{"wrong ordinal", ml.DeviceID{Library: "CUDA", ID: "1"}, []nativeProbeDevice{{Integrated: true, IntegratedKnown: true}}, false, false},
		{"wrong library", ml.DeviceID{Library: "future", ID: "0"}, []nativeProbeDevice{{Integrated: true, IntegratedKnown: true}}, false, false},
		{"invalid ordinal", ml.DeviceID{Library: "CUDA", ID: "-1"}, []nativeProbeDevice{{Integrated: true, IntegratedKnown: true}}, false, false},
		{"multiple devices", ml.DeviceID{Library: "CUDA", ID: "0"}, []nativeProbeDevice{{Integrated: true, IntegratedKnown: true}, {Index: 1, IntegratedKnown: true}}, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := cudaMemoryDevice(tc.devices, tc.id)
			if (err == nil) != tc.ok {
				t.Fatalf("qualification error = %v, want supported=%v", err, tc.ok)
			}
			if errors.Is(err, errors.ErrUnsupported) != tc.unsupported {
				t.Fatalf("qualification error = %v, want unsupported=%v", err, tc.unsupported)
			}
		})
	}
}

type failedGPUMemory struct{}

func (failedGPUMemory) Read() (ml.DeviceInfo, error) {
	return ml.DeviceInfo{}, errors.New("driver query failed")
}
func (failedGPUMemory) Close() {}

func TestGPUMemoryFailureDoesNotBecomeHostHeadroom(t *testing.T) {
	m, err := NewMemoryMonitor(nil)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	m.gpu = failedGPUMemory{}
	if observation, err := m.Read(); err == nil || !observation.SampledAt.IsZero() || observation.GPU != nil {
		t.Fatalf("required GPU failure became usable headroom: %+v, %v", observation, err)
	}
}

func TestCUDAMemoryDeviceInfo(t *testing.T) {
	id := ml.DeviceID{Library: "CUDA", ID: "0"}
	info, err := cudaMemoryDevice([]nativeProbeDevice{{
		Library: "CUDA", IndexMatchesBackend: true,
		Name: "CUDA0", Description: "NVIDIA integrated GPU", DeviceID: "0000:01:00.0",
		Integrated: true, IntegratedKnown: true, ComputeMajor: 12, ComputeMinor: 1,
		CUDADriverMajor: 13, CUDADriverMinor: 4, NVIDIADriverMajor: 590,
	}}, id)
	if err != nil {
		t.Fatal(err)
	}
	if info.DeviceID != id || !info.Integrated || info.PCIID != "0000:01:00.0" || info.Name != "CUDA0" || info.Description != "NVIDIA integrated GPU" || info.Compute() != "12.1" || info.DriverMajor != 13 || info.DriverMinor != 4 || info.NVIDIADriverMajor != 590 {
		t.Fatalf("lost native device identity or capabilities: %+v", info)
	}
}
