package toolargs

import (
	"bytes"
	"encoding/json"

	"github.com/ollama/ollama/internal/orderedmap"
)

// RenderOrderedValues combines the argument encoder's object order with the
// renderer's number spelling while keeping the live SDK values mutable.
func RenderOrderedValues(args interface {
	arguments
	json.Marshaler
},
) (*orderedmap.Map[string, json.RawMessage], error) {
	data, err := args.MarshalJSON()
	if err != nil {
		return nil, err
	}
	fields := orderedmap.New[string, json.RawMessage]()
	if err := json.Unmarshal(data, fields); err != nil {
		return nil, err
	}
	for key, value := range args.All() {
		source, ok := args.sourceJSON(key)
		if !ok {
			continue
		}
		dec := json.NewDecoder(bytes.NewReader(source))
		dec.UseNumber()
		var original any
		if err := dec.Decode(&original); err != nil {
			return nil, err
		}
		raw, _ := fields.Get(key)
		restored, err := restoreOrderedNumbers(raw, restoreNumbers(value, original))
		if err != nil {
			return nil, err
		}
		fields.Set(key, restored)
	}
	return fields, nil
}

// value has the shape of the same live JSON tree after number restoration.
// Walk raw in encoder order and take only the numeric leaves from value.
func restoreOrderedNumbers(raw json.RawMessage, value any) (json.RawMessage, error) {
	switch v := value.(type) {
	case json.Number:
		return json.Marshal(v)
	case map[string]any:
		fields := orderedmap.New[string, json.RawMessage]()
		if err := json.Unmarshal(raw, fields); err != nil {
			return nil, err
		}
		for key, child := range fields.All() {
			restored, err := restoreOrderedNumbers(child, v[key])
			if err != nil {
				return nil, err
			}
			fields.Set(key, restored)
		}
		return json.Marshal(fields)
	case []any:
		var items []json.RawMessage
		if err := json.Unmarshal(raw, &items); err != nil {
			return nil, err
		}
		for i, item := range items {
			restored, err := restoreOrderedNumbers(item, v[i])
			if err != nil {
				return nil, err
			}
			items[i] = restored
		}
		return json.Marshal(items)
	default:
		return raw, nil
	}
}
