//go:build !windows

package discover

import "runtime"

func loadBackendCachePlatform(int) backendCachePlatform {
	return backendCachePlatform{goos: runtime.GOOS}
}
