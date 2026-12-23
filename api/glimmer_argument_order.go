package api

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"maps"
)

// SetJSONOrder associates nested object key order with an already populated
// argument. The live Go values, including exact integers and json.Number, are
// not replaced by the decoder. raw is the JSON value of this argument only.
func (t *ToolCallFunctionArguments) SetJSONOrder(key string, raw []byte) error {
	live, ok := t.Get(key)
	if !ok {
		return errors.New("missing tool argument")
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	order := make(argumentOrder)
	if err := order.record(dec, live); err != nil {
		return err
	}
	if _, err := dec.Token(); err != io.EOF {
		return errors.New("trailing data after tool argument")
	}
	if t.order == nil {
		t.order = &order
	} else {
		maps.Copy(*t.order, order)
	}
	return nil
}
