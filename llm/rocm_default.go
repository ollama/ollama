//go:build !windows

package llm

func adjustPlatformLibraryPaths(paths, _ []string, _ map[string]string) []string {
	return paths
}
