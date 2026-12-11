package envconfig

import "testing"

func TestPrefixCacheBytesDefault(t *testing.T) {
	t.Setenv("OLLAMA_PREFIX_CACHE_BYTES", "")
	if got := PrefixCacheBytes(); got != 0 {
		t.Fatalf("unset prefix cache bytes = %d, want 0 (backend default)", got)
	}
}

func TestPrefixCacheBytesOverride(t *testing.T) {
	t.Setenv("OLLAMA_PREFIX_CACHE_BYTES", "34359738368")
	if got := PrefixCacheBytes(); got != 34359738368 {
		t.Fatalf("prefix cache bytes = %d, want %d", got, 34359738368)
	}
}

func TestPrefixCacheBytesInvalid(t *testing.T) {
	t.Setenv("OLLAMA_PREFIX_CACHE_BYTES", "not-a-number")
	if got := PrefixCacheBytes(); got != 0 {
		t.Fatalf("invalid prefix cache bytes = %d, want 0", got)
	}
}
