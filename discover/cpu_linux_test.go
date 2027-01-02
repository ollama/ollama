package discover

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/format"
)

func TestLimitToCgroup(t *testing.T) {
	const gib = format.GibiByte
	host := memInfo{TotalMemory: 128 * gib, FreeMemory: 80 * gib}
	for _, tt := range []struct {
		name  string
		files map[string]string
		want  memInfo
	}{
		{"not in a container", nil, host},
		{"no limit", map[string]string{"memory.max": "max", "memory.current": "1073741824"}, host},
		{"more than the machine has", map[string]string{"memory.max": "274877906944", "memory.current": "1073741824"}, host},
		{
			"limit",
			map[string]string{"memory.max": "34359738368", "memory.current": "8589934592"},
			memInfo{TotalMemory: 32 * gib, PhysicalMemory: 128 * gib, FreeMemory: 24 * gib},
		},
		{
			"files it has read",
			map[string]string{
				"memory.max": "34359738368", "memory.current": "32212254720",
				"memory.stat": "anon 2147483648\nfile 30064771072\ninactive_file 21474836480\nactive_file 8589934592\n",
			},
			memInfo{TotalMemory: 32 * gib, PhysicalMemory: 128 * gib, FreeMemory: 30 * gib},
		},
		{
			"other apps use most of the machine",
			map[string]string{"memory.max": "103079215104", "memory.current": "1073741824"},
			memInfo{TotalMemory: 96 * gib, PhysicalMemory: 128 * gib, FreeMemory: 80 * gib},
		},
		{
			"over the limit",
			map[string]string{"memory.max": "1073741824", "memory.current": "2147483648"},
			memInfo{TotalMemory: gib, PhysicalMemory: 128 * gib},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			root := t.TempDir()
			for name, data := range tt.files {
				if err := os.WriteFile(filepath.Join(root, name), []byte(data+"\n"), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			if got := limitToCgroup(host, root); got != tt.want {
				t.Fatalf("got %+v, want %+v", got, tt.want)
			}
		})
	}
}
