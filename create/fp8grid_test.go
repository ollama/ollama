package create

import (
	"encoding/binary"
	"math"
	"os"
	"testing"

	st "github.com/ollama/ollama/fs/safetensors"
)

func decodeE4M3(b byte) float64 {
	sign := 1.0
	if b&0x80 != 0 {
		sign = -1
	}
	exp, man := int(b>>3&0xf), float64(b&7)
	if exp == 0 {
		return sign * man * math.Exp2(-9)
	}
	return sign * (1 + man/8) * math.Exp2(float64(exp-7))
}

// Every finite E4M3 value and every midpoint between neighbours rounds as
// round-to-nearest-even does.
func TestE4M3RoundTrip(t *testing.T) {
	for b := range 0x7f {
		v := decodeE4M3(byte(b))
		if got := e4m3(float32(v)); got != byte(b) && !(b == 0 && got == 0) {
			t.Errorf("e4m3(%v) = %#x, want %#x", v, got, b)
		}
		if got := e4m3(float32(-v)); v != 0 && got != byte(b)|0x80 {
			t.Errorf("e4m3(%v) = %#x, want %#x", -v, got, byte(b)|0x80)
		}
		if b < 0x7e {
			mid := (v + decodeE4M3(byte(b+1))) / 2
			want := byte(b)
			if b%2 == 1 {
				want = byte(b + 1)
			}
			if got := e4m3(float32(mid)); got != want {
				t.Errorf("e4m3(midpoint %v) = %#x, want %#x", mid, got, want)
			}
		}
	}
	if e4m3(1000) != 0x7e || e4m3(-1000) != 0xfe {
		t.Error("out-of-range values must saturate to ±448")
	}
}

// TestE4M3Torch compares with torch's float8_e4m3fn cast on values in
// OLLAMA_TEST_E4M3 (raw F32) and OLLAMA_TEST_E4M3 + ".q" (the bytes).
func TestE4M3Torch(t *testing.T) {
	path := os.Getenv("OLLAMA_TEST_E4M3")
	if path == "" {
		t.Skip("set OLLAMA_TEST_E4M3")
	}
	xs, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	qs, err := os.ReadFile(path + ".q")
	if err != nil {
		t.Fatal(err)
	}
	bad := 0
	for i := range qs {
		x := math.Float32frombits(binary.LittleEndian.Uint32(xs[4*i:]))
		if got := e4m3(x); got != qs[i] && !(qs[i]&0x7f == 0 && got&0x7f == 0) {
			if bad++; bad < 10 {
				t.Errorf("e4m3(%v) = %#x, torch %#x", x, got, qs[i])
			}
		}
	}
	if bad > 0 {
		t.Fatalf("%d of %d differ", bad, len(qs))
	}
}

func TestGridE4M3Transform(t *testing.T) {
	// One row of 32: weights 0.5 * k with scale 0.25 -> 2k, rounded to the grid.
	w := make([]byte, 64)
	for k := range 32 {
		binary.LittleEndian.PutUint16(w[2*k:], uint16(math.Float32bits(0.5*float32(k))>>16))
	}
	ts := TensorSpec{Name: "w.weight", Transform: TransformGridE4M3}
	out, err := gridE4M3(ts, []*st.TensorData{
		st.NewTensorDataFromBytes("w.weight", "BF16", []int32{1, 32}, w),
		st.NewTensorDataFromBytes("w.qscale_weight", "F32", []int32{1, 1}, encodeFloat32s(0.25)),
	})
	if err != nil {
		t.Fatal(err)
	}
	if out.Dtype != "U32" || out.Shape[0] != 1 || out.Shape[1] != 8 {
		t.Fatalf("output %s %v", out.Dtype, out.Shape)
	}
	b, _ := readAll(out)
	for k := range 32 {
		if b[k] != e4m3(2*float32(k)) {
			t.Errorf("element %d = %v, want %v", k, decodeE4M3(b[k]), decodeE4M3(e4m3(2*float32(k))))
		}
	}
	scale, err := e8m0FromF32(TensorSpec{Name: "s"}, []*st.TensorData{st.NewTensorDataFromBytes("s", "F32", []int32{1, 2}, encodeFloat32s(0.25, 4096))})
	if err != nil {
		t.Fatal(err)
	}
	sb, _ := readAll(scale)
	if sb[0] != 125 || sb[1] != 139 {
		t.Errorf("e8m0 = %v, want [125 139]", sb)
	}
	if _, err := e8m0FromF32(TensorSpec{Name: "s"}, []*st.TensorData{st.NewTensorDataFromBytes("s", "F32", []int32{1}, encodeFloat32s(0.3))}); err == nil {
		t.Error("non power-of-two scale accepted")
	}
}
