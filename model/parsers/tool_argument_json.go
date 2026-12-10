package parsers

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"math"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/orderedmap"
)

// decodeToolArgumentValue decodes one JSON value. It keeps ordinary numbers
// as float64 and retains large or high-precision literals as json.Number.
func decodeToolArgumentValue(raw []byte) (any, error) {
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var value any
	if err := decoder.Decode(&value); err != nil {
		return nil, err
	}
	if _, err := decoder.Token(); err != io.EOF {
		return nil, errors.New("trailing data after tool argument value")
	}
	return normalizeToolArgumentNumbers(value), nil
}

func normalizeToolArgumentNumbers(value any) any {
	switch value := value.(type) {
	case json.Number:
		number, err := value.Float64()
		magnitude := math.Abs(number)
		const smallestNormal = 0x1p-1022
		// Subnormal floats retain fewer significant digits than normal floats.
		if err != nil || magnitude >= 1<<53 || (magnitude > 0 && magnitude < smallestNormal) {
			return value
		}
		// A float64 can round-trip at least 15 significant decimal digits.
		// Check longer literals against its shortest round-trip representation.
		literal := string(value)
		if len(literal) > 15 && literal != strconv.FormatFloat(number, 'g', -1, 64) && literal != strconv.FormatFloat(number, 'f', -1, 64) {
			return value
		}
		if number == 0 {
			mantissa := literal
			if exponent := strings.IndexAny(mantissa, "eE"); exponent >= 0 {
				mantissa = mantissa[:exponent]
			}
			if strings.ContainsAny(mantissa, "123456789") {
				return value
			}
		}
		return number
	case []any:
		for i, item := range value {
			value[i] = normalizeToolArgumentNumbers(item)
		}
	case map[string]any:
		for key, item := range value {
			value[key] = normalizeToolArgumentNumbers(item)
		}
	}
	return value
}

func decodeConstrainedToolArguments(raw []byte, args *api.ToolCallFunctionArguments) error {
	var values orderedmap.Map[string, json.RawMessage]
	if err := json.Unmarshal(raw, &values); err != nil {
		return err
	}
	parsed := api.NewToolCallFunctionArguments()
	for key, rawValue := range values.All() {
		value, err := decodeToolArgumentValue(rawValue)
		if err != nil {
			return err
		}
		parsed.Set(key, value)
	}
	*args = parsed
	return nil
}
