package format

import (
	"strconv"
	"testing"
)

func TestHumanBytes(t *testing.T) {
	type testCase struct {
		input    int64
		expected string
	}

	tests := []testCase{
		// Test bytes (B)
		{0, "0 B"},
		{1, "1 B"},
		{999, "999 B"},

		// Test kilobytes (KB)
		{1000, "1 KB"},
		{1500, "1.5 KB"},
		{999999, "999 KB"},

		// Test megabytes (MB)
		{1000000, "1 MB"},
		{1500000, "1.5 MB"},
		{999999999, "999 MB"},

		// Test gigabytes (GB)
		{1000000000, "1 GB"},
		{1500000000, "1.5 GB"},
		{999999999999, "999 GB"},

		// Test terabytes (TB)
		{1000000000000, "1 TB"},
		{1500000000000, "1.5 TB"},
		{1999999999999, "2.0 TB"},

		// Test fractional values
		{1234, "1.2 KB"},
		{1234567, "1.2 MB"},
		{1234567890, "1.2 GB"},
	}

	for _, tc := range tests {
		t.Run(tc.expected, func(t *testing.T) {
			result := HumanBytes(tc.input)
			if result != tc.expected {
				t.Errorf("Expected %s, got %s", tc.expected, result)
			}
		})
	}
}

func TestHumanBytes2(t *testing.T) {
	type testCase struct {
		input    uint64
		expected string
	}

	tests := []testCase{
		// Test bytes (B)
		{0, "0 B"},
		{1, "1 B"},
		{1023, "1023 B"},

		// Test kibibytes (KiB)
		{1024, "1.0 KiB"},
		{1536, "1.5 KiB"},
		{1048524, "1023.9 KiB"},
		{1048525, "1.0 MiB"},
		{1048575, "1.0 MiB"},

		// Test mebibytes (MiB)
		{1048576, "1.0 MiB"},
		{1572864, "1.5 MiB"},
		{1073689395, "1023.9 MiB"},
		{1073689396, "1.0 GiB"},
		{1073741823, "1.0 GiB"},

		// Test gibibytes (GiB)
		{1073741824, "1.0 GiB"},
		{1610612736, "1.5 GiB"},
		{2147483648, "2.0 GiB"},
	}

	for _, tc := range tests {
		t.Run(tc.expected, func(t *testing.T) {
			result := HumanBytes2(tc.input)
			if result != tc.expected {
				t.Errorf("Expected %s, got %s", tc.expected, result)
			}
		})
	}
}

func TestParseBytes(t *testing.T) {
	for _, tt := range []struct {
		input string
		want  int64
	}{
		{"0", 0},
		{"123456", 123456},
		{"20GiB", 20 << 30},
		{"1.5 GiB", 3 << 29},
		{"2gb", 2000000000},
		{"1KiB", 1024},
		{"1.25 MB", 1250000},
		{"1TB", 1000000000000},
		{"1TiB", 1 << 40},
		{"9223372036854775807", 9223372036854775807},
	} {
		t.Run(tt.input, func(t *testing.T) {
			got, err := ParseBytes(tt.input)
			if err != nil || got != tt.want {
				t.Fatalf("ParseBytes(%q) = %d, %v; want %d", tt.input, got, err, tt.want)
			}
		})
	}
	for _, value := range []string{"", "GiB", "-1", "NaN", "Inf", "10%", "1e3", "1/2GiB", "0.1B", "9223372036854775808", "8388608TiB", "1..0GiB"} {
		t.Run(value, func(t *testing.T) {
			if got, err := ParseBytes(value); err == nil {
				t.Fatalf("accepted %q as %d", value, got)
			}
		})
	}
}

func FuzzParseBytes(f *testing.F) {
	for _, seed := range []string{"0", "20GiB", "1.5 GiB", "1.1B", "9223372036854775807", "-1", "10%"} {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, input string) {
		n, err := ParseBytes(input)
		if err != nil {
			return
		}
		if n < 0 {
			t.Fatalf("negative byte count: %d", n)
		}
		got, err := ParseBytes(strconv.FormatInt(n, 10))
		if err != nil || got != n {
			t.Fatalf("byte round trip: got %d, %v; want %d", got, err, n)
		}
	})
}
