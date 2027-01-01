// Package toolargs decodes tool JSON without losing numeric precision.
package toolargs

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
)

// Unmarshal decodes exactly one JSON value without converting numbers to float64.
func Unmarshal(data []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		if err != nil {
			return err
		}
		return errors.New("unexpected data after JSON value")
	}
	return nil
}
