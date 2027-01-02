package mlxrunner

import "testing"

func TestPrefixCacheBudgetDefault(t *testing.T) {
	t.Setenv("OLLAMA_PREFIX_CACHE_BYTES", "")
	if got, want := prefixCacheBudget(), int64(8<<30); got != want {
		t.Fatalf("default prefix cache budget = %d, want %d", got, want)
	}
}

func TestPrefixCacheBudgetOverride(t *testing.T) {
	t.Setenv("OLLAMA_PREFIX_CACHE_BYTES", "34359738368")
	if got, want := prefixCacheBudget(), int64(34359738368); got != want {
		t.Fatalf("prefix cache budget = %d, want %d", got, want)
	}
}

func TestSnapshotLimitUsesConfiguredBudget(t *testing.T) {
	t.Setenv("OLLAMA_PREFIX_CACHE_BYTES", "34359738368")
	r := &Runner{parallel: 2}
	if got, want := r.snapshotLimit(), int64(34359738368/2); got != want {
		t.Fatalf("snapshot limit = %d, want %d", got, want)
	}
}

func TestSnapshotLimitDefaultsToBudget(t *testing.T) {
	t.Setenv("OLLAMA_PREFIX_CACHE_BYTES", "")
	r := &Runner{parallel: 2}
	if got, want := r.snapshotLimit(), int64(8<<30)/2; got != want {
		t.Fatalf("snapshot limit = %d, want %d", got, want)
	}
}
