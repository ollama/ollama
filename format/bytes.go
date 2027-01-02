package format

import (
	"fmt"
	"math"
	"math/big"
	"strings"
)

const (
	Byte = 1

	KiloByte = Byte * 1000
	MegaByte = KiloByte * 1000
	GigaByte = MegaByte * 1000
	TeraByte = GigaByte * 1000

	KibiByte = Byte * 1024
	MebiByte = KibiByte * 1024
	GibiByte = MebiByte * 1024
)

// ParseBytes accepts a nonnegative byte count, optionally followed by a decimal
// (KB, MB, GB, TB) or binary (KiB, MiB, GiB, TiB) unit. Fractional quantities
// must resolve to whole bytes.
func ParseBytes(s string) (int64, error) {
	value := strings.TrimSpace(s)
	i := strings.IndexFunc(value, func(r rune) bool { return (r < '0' || r > '9') && r != '.' })
	if i < 0 {
		i = len(value)
	}
	units := map[string]int64{
		"": 1, "B": 1, "KB": KiloByte, "MB": MegaByte, "GB": GigaByte, "TB": TeraByte,
		"KIB": KibiByte, "MIB": MebiByte, "GIB": GibiByte, "TIB": 1 << 40,
	}
	multiplier, ok := units[strings.ToUpper(strings.TrimSpace(value[i:]))]
	n, parsed := new(big.Rat).SetString(value[:i])
	if !ok || !parsed {
		return 0, fmt.Errorf("invalid byte size %q", s)
	}
	n.Mul(n, new(big.Rat).SetInt64(multiplier))
	if !n.IsInt() || !n.Num().IsInt64() || n.Sign() < 0 {
		return 0, fmt.Errorf("byte size %q is not a nonnegative whole-byte count within int64", s)
	}
	return n.Num().Int64(), nil
}

func HumanBytes(b int64) string {
	var value float64
	var unit string

	switch {
	case b >= TeraByte:
		value = float64(b) / TeraByte
		unit = "TB"
	case b >= GigaByte:
		value = float64(b) / GigaByte
		unit = "GB"
	case b >= MegaByte:
		value = float64(b) / MegaByte
		unit = "MB"
	case b >= KiloByte:
		value = float64(b) / KiloByte
		unit = "KB"
	default:
		return fmt.Sprintf("%d B", b)
	}

	switch {
	case value >= 10:
		return fmt.Sprintf("%d %s", int(value), unit)
	case value != math.Trunc(value):
		return fmt.Sprintf("%.1f %s", value, unit)
	default:
		return fmt.Sprintf("%d %s", int(value), unit)
	}
}

func HumanBytes2(b uint64) string {
	switch {
	case b >= GibiByte:
		return fmt.Sprintf("%.1f GiB", float64(b)/GibiByte)
	case b >= MebiByte:
		formatted := fmt.Sprintf("%.1f MiB", float64(b)/MebiByte)
		if formatted == "1024.0 MiB" {
			return "1.0 GiB"
		}
		return formatted
	case b >= KibiByte:
		formatted := fmt.Sprintf("%.1f KiB", float64(b)/KibiByte)
		if formatted == "1024.0 KiB" {
			return "1.0 MiB"
		}
		return formatted
	default:
		return fmt.Sprintf("%d B", b)
	}
}
