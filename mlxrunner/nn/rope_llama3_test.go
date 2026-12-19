package nn

import (
	"math"
	"testing"
)

// TestLlama3InvFreqsReference checks Llama-3.1-8B's frequencies against
// values computed from HF's formula in Python.
func TestLlama3InvFreqsReference(t *testing.T) {
	rp := &RopeParameters{
		RopeType:                      "llama3",
		Factor:                        8,
		LowFreqFactor:                 1,
		HighFreqFactor:                4,
		OriginalMaxPositionEmbeddings: 8192,
	}
	got := Llama3InvFreqs(128, 500000, rp)
	if len(got) != 64 {
		t.Fatalf("len = %d, want 64", len(got))
	}

	want := map[int]float64{
		// wavelen < 2048: unchanged
		0:  1.0,
		1:  0.8146172338565447,
		20: 0.016560440080994446,
		28: 0.0032114459947525913,
		// 2048 <= wavelen <= 8192: interpolated
		29: 0.002166570763503359,
		30: 0.0013718935677611381,
		32: 0.0005248461609929547,
		34: 0.00017850781276799638,
		// wavelen > 8192: divided by 8
		35: 9.556212353964683e-05,
		48: 6.647869871181236e-06,
		63: 3.068925988914511e-07,
	}
	for i, w := range want {
		if rel := math.Abs(got[i]-w) / w; !(rel <= 1e-12) {
			t.Errorf("inv_freq[%d] = %.17g, want %.17g (rel err %g)", i, got[i], w, rel)
		}
	}

	for i, inv := range got {
		base := 1 / math.Pow(500000, float64(2*i)/128)
		ratio := inv / base
		switch {
		case i <= 28:
			if ratio != 1 {
				t.Errorf("dim %d: ratio %g, want unscaled", i, ratio)
			}
		case i >= 35:
			if math.Abs(ratio-1.0/8) > 1e-15 {
				t.Errorf("dim %d: ratio %g, want 1/8", i, ratio)
			}
		default:
			if !(ratio > 1.0/8 && ratio < 1) {
				t.Errorf("dim %d: ratio %g, want strictly between 1/8 and 1", i, ratio)
			}
		}
	}
}

// TestLlama3InvFreqsBoundaries puts each band edge just either side of the
// only wavelength (2*pi with dim 2).
func TestLlama3InvFreqsBoundaries(t *testing.T) {
	const orig = 1000
	const eps = 1e-4
	edge := orig / (2 * math.Pi)
	for _, tc := range []struct {
		name      string
		low, high float64
		want      float64 // exact result; 0 means interpolated
		near      float64 // interpolated result is within 1e-3 of this
	}{
		{"below high edge", edge / 4, edge * (1 - eps), 1, 0},
		{"above high edge", edge / 4, edge * (1 + eps), 0, 1},
		{"above low edge", edge * (1 + eps), edge * 4, 1.0 / 8, 0},
		{"below low edge", edge * (1 - eps), edge * 4, 0, 1.0 / 8},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rp := &RopeParameters{
				Factor:                        8,
				LowFreqFactor:                 float32(tc.low),
				HighFreqFactor:                float32(tc.high),
				OriginalMaxPositionEmbeddings: orig,
			}
			got := Llama3InvFreqs(2, 10000, rp)[0]
			if tc.want != 0 {
				if got != tc.want {
					t.Errorf("inv_freq = %.17g, want exactly %g", got, tc.want)
				}
				return
			}
			if !(got > 1.0/8 && got < 1) {
				t.Errorf("inv_freq = %.17g, want in the smoothed band (1/8, 1)", got)
			}
			if math.Abs(got-tc.near) > 1e-3 {
				t.Errorf("inv_freq = %.17g, want within 1e-3 of %g", got, tc.near)
			}
		})
	}
}
