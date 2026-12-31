// Package toolargs decodes tool JSON without losing numeric precision.
package toolargs

import (
	"bytes"
	"encoding/json"
	"errors"
)

// Unmarshal decodes exactly one JSON value without converting numbers to float64.
func Unmarshal(data []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	if len(bytes.Trim(data[dec.InputOffset():], " \t\r\n")) != 0 {
		return errors.New("unexpected data after JSON value")
	}
	return nil
}
