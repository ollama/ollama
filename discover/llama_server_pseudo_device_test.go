package discover

import "testing"

func TestParseLlamaServerDevicesSkipsZeroMemoryWithoutAdvancingIndex(t *testing.T) {
	output := `Available devices:
  BLAS: OpenBLAS (0 MiB, 0 MiB free)
  CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 23592 MiB free)
`
	stderr := `Device 0: NVIDIA GeForce RTX 4090, compute capability 8.6, VMM: yes, VRAM: 24564 MiB
system_info: n_threads = 8 | CUDA : ARCHS = 860 |
`

	devices := parseLlamaServerDevicesWithNative(output, stderr, []string{"/lib/ollama"}, nil)
	if len(devices) != 1 {
		t.Fatalf("got %d devices, want 1", len(devices))
	}
	if got := devices[0].ID; got != "0" {
		t.Errorf("device ID = %q, want 0", got)
	}
	if got := devices[0].Compute(); got != "8.6" {
		t.Errorf("device compute = %q, want 8.6", got)
	}
}
