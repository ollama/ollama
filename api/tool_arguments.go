package api

import (
	"bytes"
	"encoding/json"
	"maps"
	"reflect"
	"slices"

	"github.com/ollama/ollama/internal/orderedmap"
)

// Key order belongs to the particular decoded object, even if an SDK caller
// moves it within an array. The live map holds all values and mutations.
type argumentOrder map[reflect.Value][]string

func (t *ToolCallFunctionArguments) decodeFields(fields *orderedmap.Map[string, json.RawMessage]) error {
	var order argumentOrder
	for key, field := range fields.All() {
		dec := json.NewDecoder(bytes.NewReader(field))
		dec.UseNumber()
		value, err := decodeArgumentValue(dec, &order)
		if err != nil {
			return err
		}
		t.om.Set(key, value)
	}
	if len(order) > 0 {
		t.order = &order
	}
	return nil
}

// Decode values with json.Number while recording nested object key order.
func decodeArgumentValue(dec *json.Decoder, order *argumentOrder) (any, error) {
	token, err := dec.Token()
	if err != nil {
		return nil, err
	}
	switch token {
	case json.Delim('{'):
		fields := make(map[string]any)
		var keys []string
		for dec.More() {
			key, err := dec.Token()
			if err != nil {
				return nil, err
			}
			name := key.(string)
			if _, exists := fields[name]; !exists {
				keys = append(keys, name)
			}
			value, err := decodeArgumentValue(dec, order)
			if err != nil {
				return nil, err
			}
			fields[name] = value
		}
		if _, err := dec.Token(); err != nil {
			return nil, err
		}
		if len(fields) > 0 {
			if *order == nil {
				*order = make(argumentOrder)
			}
			(*order)[reflect.ValueOf(fields)] = keys
		}
		return fields, nil
	case json.Delim('['):
		items := make([]any, 0)
		for dec.More() {
			item, err := decodeArgumentValue(dec, order)
			if err != nil {
				return nil, err
			}
			items = append(items, item)
		}
		if _, err := dec.Token(); err != nil {
			return nil, err
		}
		return items, nil
	default:
		return token, nil
	}
}

// The length distinguishes two views starting at the same slice element.
type argumentContainer struct {
	address uintptr
	length  int
}

type orderedArgumentWriter struct {
	bytes.Buffer
	order    argumentOrder
	visiting map[argumentContainer]bool
}

func (t ToolCallFunctionArguments) encode() ([]byte, error) {
	w := orderedArgumentWriter{order: *t.order, visiting: make(map[argumentContainer]bool)}
	w.WriteByte('{')
	for name, value := range t.om.All() {
		if err := w.field(name, value); err != nil {
			return nil, err
		}
	}
	w.WriteByte('}')
	return w.Bytes(), nil
}

func (w *orderedArgumentWriter) field(name string, value any) error {
	if w.Bytes()[w.Len()-1] != '{' {
		w.WriteByte(',')
	}
	key, err := json.Marshal(name)
	if err != nil {
		return err
	}
	w.Write(key)
	w.WriteByte(':')
	return w.value(value)
}

func (w *orderedArgumentWriter) value(value any) error {
	switch v := value.(type) {
	case map[string]any, []any:
		ref := reflect.ValueOf(v)
		if ref.IsNil() {
			w.WriteString("null")
			return nil
		}
		id := argumentContainer{ref.Pointer(), ref.Len()}
		if w.visiting[id] {
			return &json.UnsupportedValueError{Value: ref, Str: "encountered a cycle via " + ref.Type().String()}
		}
		w.visiting[id] = true
		defer delete(w.visiting, id)
	default:
		b, err := json.Marshal(value)
		w.Write(b)
		return err
	}
	switch v := value.(type) {
	case map[string]any:
		w.WriteByte('{')
		keys := w.order[reflect.ValueOf(v)]
		written := 0
		for _, key := range keys {
			if child, ok := v[key]; ok {
				if err := w.field(key, child); err != nil {
					return err
				}
				written++
			}
		}
		if written < len(v) {
			added := maps.Clone(v)
			for _, k := range keys {
				delete(added, k)
			}
			for _, k := range slices.Sorted(maps.Keys(added)) {
				if err := w.field(k, added[k]); err != nil {
					return err
				}
			}
		}
		w.WriteByte('}')
	case []any:
		w.WriteByte('[')
		for i, item := range v {
			if i > 0 {
				w.WriteByte(',')
			}
			if err := w.value(item); err != nil {
				return err
			}
		}
		w.WriteByte(']')
	}
	return nil
}
