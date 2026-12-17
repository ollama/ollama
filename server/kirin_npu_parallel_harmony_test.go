//go:build harmonyos

package server

import "testing"

func TestKirinNPUSafeParallelCap(t *testing.T) {
	cases := []struct {
		name      string
		numCtx    int
		requested int
		explicit  bool
		want      int
	}{
		{name: "default_8k_auto_4", numCtx: 8192, requested: 1, explicit: false, want: 4},
		{name: "default_64k_auto_4", numCtx: 65536, requested: 1, explicit: false, want: 4},
		{name: "default_128k_capped_2", numCtx: 131072, requested: 1, explicit: false, want: 2},
		{name: "default_256k_capped_1", numCtx: 262144, requested: 1, explicit: false, want: 1},
		{name: "explicit_1_respected", numCtx: 8192, requested: 1, explicit: true, want: 1},
		{name: "explicit_8_allowed_8k", numCtx: 8192, requested: 8, explicit: true, want: 8},
		{name: "explicit_20_capped_16", numCtx: 8192, requested: 20, explicit: true, want: 16},
		{name: "explicit_8_capped_2_at_128k", numCtx: 131072, requested: 8, explicit: true, want: 2},
		{name: "explicit_4_capped_1_at_256k", numCtx: 262144, requested: 4, explicit: true, want: 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := kirinNPUSafeParallelCap(tc.numCtx, tc.requested, tc.explicit); got != tc.want {
				t.Fatalf("kirinNPUSafeParallelCap(%d, %d, %v) = %d, want %d", tc.numCtx, tc.requested, tc.explicit, got, tc.want)
			}
		})
	}
}
