package toolargs

import (
	"encoding/json"
	"math"
	"strconv"
	"testing"
)

func TestInt(t *testing.T) {
	for _, tc := range []struct {
		input string
		want  int
		ok    bool
	}{
		{"20e-1", 2, true},
		{"-0.00120E+4", -12, true},
		{"-0.0e999999999999999999999", 0, true},
		{strconv.Itoa(math.MinInt) + ".0", math.MinInt, true},
		{strconv.Itoa(math.MaxInt) + ".0", math.MaxInt, true},
		{"1.99999999999999999", 0, false},
		{"1e-400", 0, false},
		{"1e19", 0, false},
		{"10e" + strconv.Itoa(math.MaxInt), 0, false},
		{"0.1e" + strconv.Itoa(math.MinInt), 0, false},
		{"1e999999999999999999999", 0, false},
		{"1e", 0, false},
	} {
		if got, ok := Int(json.Number(tc.input)); ok != tc.ok || ok && got != tc.want {
			t.Errorf("Int(%s) = %d, %t, want %d, %t", tc.input, got, ok, tc.want, tc.ok)
		}
	}
}

func TestFloat64(t *testing.T) {
	for _, tc := range []struct {
		input json.Number
		want  float64
	}{
		{"0.1", 0.1},
		{"-5.00E-1", -0.5},
		{"12300e-2", 123},
		{"-0.0e999999999999999999999", 0},
		{"5e-324", 5e-324},
		{"1e16", 1e16},
	} {
		if got, ok := Float64(tc.input); !ok || got != tc.want {
			t.Errorf("Float64(%s) = %v, %t, want %v, true", tc.input, got, ok, tc.want)
		}
	}
	for _, n := range []json.Number{"1.99999999999999999", "-9007199254740993.0", "1e-400", "1e1000000000"} {
		if got, ok := Float64(n); ok {
			t.Errorf("Float64(%s) would change the value to %v", n, got)
		}
	}
}
