package agent

import (
	"encoding/json"
	"testing"
)

func TestRequiredStringArg(t *testing.T) {
	tests := []struct {
		name    string
		args    map[string]any
		want    string
		wantErr string
	}{
		{name: "present", args: map[string]any{"key": "value"}, want: "value"},
		{name: "untrimmed", args: map[string]any{"key": "  value  "}, want: "  value  "},
		{name: "missing", args: map[string]any{}, wantErr: "key parameter is required"},
		{name: "wrong type", args: map[string]any{"key": 3}, wantErr: "key parameter is required"},
		{name: "empty", args: map[string]any{"key": ""}, wantErr: "key parameter is required"},
		{name: "whitespace", args: map[string]any{"key": " \t\n "}, wantErr: "key parameter is required"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := RequiredStringArg(tt.args, "key")
			if tt.wantErr != "" {
				if err == nil || err.Error() != tt.wantErr {
					t.Fatalf("RequiredStringArg() error = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("RequiredStringArg() unexpected error: %v", err)
			}
			if got != tt.want {
				t.Fatalf("RequiredStringArg() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestOptionalIntArg(t *testing.T) {
	tests := []struct {
		name    string
		args    map[string]any
		want    int
		wantOK  bool
		wantErr string
	}{
		{name: "missing", args: map[string]any{}, wantOK: false},
		{name: "int", args: map[string]any{"key": 5}, want: 5, wantOK: true},
		{name: "int64", args: map[string]any{"key": int64(7)}, want: 7, wantOK: true},
		{name: "json number", args: map[string]any{"key": json.Number("30")}, want: 30, wantOK: true},
		{name: "negative json number", args: map[string]any{"key": json.Number("-30")}, want: -30, wantOK: true},
		{name: "whole decimal", args: map[string]any{"key": json.Number("3.0")}, want: 3, wantOK: true},
		{name: "negative zero", args: map[string]any{"key": json.Number("-0.0")}, want: 0, wantOK: true},
		{name: "whole exponent", args: map[string]any{"key": json.Number("1e3")}, want: 1000, wantOK: true},
		{name: "positive sign exponent", args: map[string]any{"key": json.Number("1e+3")}, want: 1000, wantOK: true},
		{name: "fractional exponent whole", args: map[string]any{"key": json.Number("1.5e2")}, want: 150, wantOK: true},
		{name: "negative exponent whole", args: map[string]any{"key": json.Number("100e-2")}, want: 1, wantOK: true},
		{name: "zero huge exponent", args: map[string]any{"key": json.Number("0e100000000000000000000")}, want: 0, wantOK: true},
		{name: "fractional number", args: map[string]any{"key": json.Number("1.0000000000000001")}, wantOK: true, wantErr: "key must be a whole number"},
		{name: "oversized number", args: map[string]any{"key": json.Number("9223372036854775808")}, wantOK: true, wantErr: "key must be a whole number"},
		{name: "huge positive exponent", args: map[string]any{"key": json.Number("1e1000000000")}, wantOK: true, wantErr: "key must be a whole number"},
		{name: "huge negative exponent", args: map[string]any{"key": json.Number("1e-1000000000")}, wantOK: true, wantErr: "key must be a whole number"},
		{name: "min int64 exponent", args: map[string]any{"key": json.Number("1.0e-9223372036854775808")}, wantOK: true, wantErr: "key must be a whole number"},
		{name: "non-json fraction", args: map[string]any{"key": json.Number("6/2")}, wantOK: true, wantErr: "key must be a whole number"},
		{name: "non-json hex", args: map[string]any{"key": json.Number("0x10")}, wantOK: true, wantErr: "key must be a whole number"},
		{name: "leading space json number", args: map[string]any{"key": json.Number(" 5 ")}, wantOK: true, wantErr: "key must be a whole number"},
		{name: "whole float", args: map[string]any{"key": float64(42)}, want: 42, wantOK: true},
		{name: "fractional float", args: map[string]any{"key": 1.5}, wantOK: true, wantErr: "key must be a whole number"},
		{name: "numeric string", args: map[string]any{"key": " 12 "}, want: 12, wantOK: true},
		{name: "empty string", args: map[string]any{"key": "  "}, wantOK: false},
		{name: "non-numeric string", args: map[string]any{"key": "twelve"}, wantOK: true, wantErr: "key must be a whole number"},
		{name: "wrong type", args: map[string]any{"key": true}, wantOK: true, wantErr: "key must be a whole number"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok, err := OptionalIntArg(tt.args, "key")
			if ok != tt.wantOK {
				t.Fatalf("OptionalIntArg() ok = %v, want %v", ok, tt.wantOK)
			}
			if tt.wantErr != "" {
				if err == nil || err.Error() != tt.wantErr {
					t.Fatalf("OptionalIntArg() error = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("OptionalIntArg() unexpected error: %v", err)
			}
			if got != tt.want {
				t.Fatalf("OptionalIntArg() = %d, want %d", got, tt.want)
			}
		})
	}
}

func TestOptionalBoolArg(t *testing.T) {
	tests := []struct {
		name   string
		args   map[string]any
		want   bool
		wantOK bool
	}{
		{name: "missing", args: map[string]any{}, wantOK: false},
		{name: "true", args: map[string]any{"key": true}, want: true, wantOK: true},
		{name: "false", args: map[string]any{"key": false}, want: false, wantOK: true},
		{name: "string true", args: map[string]any{"key": "true"}, wantOK: false},
		{name: "wrong type", args: map[string]any{"key": 1}, wantOK: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := OptionalBoolArg(tt.args, "key")
			if ok != tt.wantOK || got != tt.want {
				t.Fatalf("OptionalBoolArg() = (%v, %v), want (%v, %v)", got, ok, tt.want, tt.wantOK)
			}
		})
	}
}
