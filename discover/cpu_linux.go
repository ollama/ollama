package discover

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/ollama/ollama/format"
)

func GetCPUMem() (memInfo, error) {
	mem, err := getCPUMem()
	if err != nil {
		return memInfo{}, err
	}
	return limitToCgroup(mem, "/sys/fs/cgroup"), nil
}

func getCPUMem() (memInfo, error) {
	var mem memInfo
	var total, available, free, buffers, cached, freeSwap uint64
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return mem, err
	}
	defer f.Close()
	s := bufio.NewScanner(f)
	for s.Scan() {
		line := s.Text()
		switch {
		case strings.HasPrefix(line, "MemTotal:"):
			_, err = fmt.Sscanf(line, "MemTotal:%d", &total)
		case strings.HasPrefix(line, "MemAvailable:"):
			_, err = fmt.Sscanf(line, "MemAvailable:%d", &available)
		case strings.HasPrefix(line, "MemFree:"):
			_, err = fmt.Sscanf(line, "MemFree:%d", &free)
		case strings.HasPrefix(line, "Buffers:"):
			_, err = fmt.Sscanf(line, "Buffers:%d", &buffers)
		case strings.HasPrefix(line, "Cached:"):
			_, err = fmt.Sscanf(line, "Cached:%d", &cached)
		case strings.HasPrefix(line, "SwapFree:"):
			_, err = fmt.Sscanf(line, "SwapFree:%d", &freeSwap)
		default:
			continue
		}
		if err != nil {
			return mem, err
		}
	}
	mem.TotalMemory = total * format.KibiByte
	mem.FreeSwap = freeSwap * format.KibiByte
	if available > 0 {
		mem.FreeMemory = available * format.KibiByte
	} else {
		mem.FreeMemory = (free + buffers + cached) * format.KibiByte
	}
	return mem, nil
}

// limitToCgroup lowers the machine's memory to what a container can use of it.
func limitToCgroup(mem memInfo, root string) memInfo {
	limit, err := getUint64ValueFromFile(filepath.Join(root, "memory.max"))
	if err != nil || limit >= mem.TotalMemory {
		return mem // no limit
	}
	mem.PhysicalMemory, mem.TotalMemory = mem.TotalMemory, limit
	mem.FreeMemory = min(mem.FreeMemory, limit)
	if used, err := getUint64ValueFromFile(filepath.Join(root, "memory.current")); err == nil {
		// Files that were read count as used, but make room when memory is needed.
		used -= min(used, cgroupFileCache(filepath.Join(root, "memory.stat")))
		mem.FreeMemory = min(mem.FreeMemory, limit-min(limit, used))
	}
	return mem
}

func cgroupFileCache(path string) (bytes uint64) {
	stat, err := os.ReadFile(path)
	if err != nil {
		return 0
	}
	for line := range strings.Lines(string(stat)) {
		name, value, _ := strings.Cut(strings.TrimSpace(line), " ")
		if name == "active_file" || name == "inactive_file" {
			n, _ := strconv.ParseUint(value, 10, 64)
			bytes += n
		}
	}
	return bytes
}

func getUint64ValueFromFile(path string) (uint64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	s := bufio.NewScanner(f)
	for s.Scan() {
		line := s.Text()
		return strconv.ParseUint(line, 10, 64)
	}
	return 0, errors.New("empty file content")
}
