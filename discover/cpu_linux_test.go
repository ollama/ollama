package discover

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestGetCPUMemKeepsPhysicalMemory(t *testing.T) {
	host, err := getCPUMem()
	require.NoError(t, err)

	// With a cgroup memory limit, TotalMemory is the limit. PhysicalMemory is not.
	mem, err := GetCPUMem()
	require.NoError(t, err)
	require.NotZero(t, mem.PhysicalMemory)
	require.Equal(t, host.TotalMemory, mem.PhysicalMemory)
}
