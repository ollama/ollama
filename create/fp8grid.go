package create

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"

	"github.com/ollama/ollama/fs/safetensors"
)

// maxGridBytes bounds the in-memory grid transforms; the largest NemoChonk
// trunk weight with a block scale is 72 MiB of BF16.
const maxGridBytes = 512 << 20

func readAll(td *safetensors.TensorData) ([]byte, error) {
	if td.Size > maxGridBytes {
		return nil, fmt.Errorf("%s exceeds %d MiB", td.Name, maxGridBytes>>20)
	}
	b := make([]byte, td.Size)
	_, err := io.ReadFull(td.Reader(), b)
	return b, err
}

// gridE4M3 divides a [rows, cols] BF16 weight by its [rows, cols/32] F32 block
// scale and rounds to E4M3 (nearest even, saturating at 448), as the
// publisher's reference does at load. The bytes are relabeled as U32 words.
func gridE4M3(ts TensorSpec, sources []*safetensors.TensorData) (*safetensors.TensorData, error) {
	if len(sources) != 2 {
		return nil, fmt.Errorf("grid_e4m3 expects a weight and its scale")
	}
	w, s := sources[0], sources[1]
	if w.Dtype != "BF16" || s.Dtype != "F32" || len(w.Shape) != 2 || len(s.Shape) != 2 ||
		w.Shape[1]%32 != 0 || s.Shape[0] != w.Shape[0] || s.Shape[1] != w.Shape[1]/32 {
		return nil, fmt.Errorf("grid_e4m3: %s %s %v needs a 1x32 F32 block scale, got %s %v", w.Name, w.Dtype, w.Shape, s.Dtype, s.Shape)
	}
	wb, err := readAll(w)
	if err != nil {
		return nil, err
	}
	sb, err := readAll(s)
	if err != nil {
		return nil, err
	}
	n := len(wb) / 2
	out := make([]byte, n)
	for i := range n {
		v := math.Float32frombits(uint32(binary.LittleEndian.Uint16(wb[2*i:])) << 16)
		scale := math.Float32frombits(binary.LittleEndian.Uint32(sb[4*(i/32):]))
		out[i] = e4m3(v / scale)
	}
	return safetensors.NewTensorDataFromBytes(ts.Name, "U32", []int32{w.Shape[0], w.Shape[1] / 4}, out), nil
}

// e4m3 rounds to the nearest E4M3 (fn) value, ties to even, saturating to 448.
func e4m3(x float32) byte {
	var sign byte
	if math.Signbit(float64(x)) {
		sign, x = 0x80, -x
	}
	if x != x { // NaN
		return sign | 0x7f
	}
	if x >= 448 {
		return sign | 0x7e
	}
	// Subnormals step by 2^-9; normals have 3 mantissa bits.
	exp := math.Floor(math.Log2(float64(x)))
	if x == 0 || exp < -6 {
		q := math.RoundToEven(float64(x) * 512) // multiples of 2^-9
		if q >= 8 {
			return sign | 0x08 // rounds up to the smallest normal, 2^-6
		}
		return sign | byte(q)
	}
	m := math.RoundToEven((float64(x)/math.Exp2(exp) - 1) * 8)
	if m == 8 {
		m, exp = 0, exp+1
	}
	if exp > 8 || exp == 8 && m > 6 {
		return sign | 0x7e
	}
	return sign | byte(exp+7)<<3 | byte(m)
}

// e8m0FromF32 stores power-of-two F32 scales as their biased exponents.
func e8m0FromF32(ts TensorSpec, sources []*safetensors.TensorData) (*safetensors.TensorData, error) {
	if len(sources) != 1 || sources[0].Dtype != "F32" {
		return nil, fmt.Errorf("e8m0_from_f32 expects one F32 scale")
	}
	b, err := readAll(sources[0])
	if err != nil {
		return nil, err
	}
	out := make([]byte, len(b)/4)
	for i := range out {
		bits := binary.LittleEndian.Uint32(b[4*i:])
		exp := bits >> 23 & 0xff
		if bits&0x807fffff != 0 || exp == 0 || exp == 0xff {
			return nil, fmt.Errorf("%s: scale %v is not a positive normal power of two", sources[0].Name, math.Float32frombits(bits))
		}
		out[i] = byte(exp)
	}
	return safetensors.NewTensorDataFromBytes(ts.Name, "U8", sources[0].Shape, out), nil
}
