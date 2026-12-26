package openai

// The models-metadata extension for /v1/models: every model carries describedby, an OCI content
// descriptor for the grammar its route profile is written in. The descriptor is validated against
// that grammar. A key outside it is logged as a warning, never returned as an error.

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"strings"
)

// Descriptor is an OCI content descriptor (opencontainers/image-spec descriptor.md).
type Descriptor struct {
	MediaType string   `json:"mediaType"`
	Digest    string   `json:"digest"`
	Size      int      `json:"size"`
	URLs      []string `json:"urls,omitempty"`
}

// Warning is one key the grammar does not recognize, or one value outside it.
type Warning struct {
	Path    string
	Message string
}

type grammarSpec struct {
	types    map[string]bool
	values   []string
	nullable bool
}

var grammarPaths = parseGrammar(grammarTable)

func parseGrammar(table string) map[string]grammarSpec {
	paths := make(map[string]grammarSpec)
	for _, line := range strings.Split(table, "\n") {
		if strings.TrimSpace(line) == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Split(line, "\t")
		for len(fields) < 4 {
			fields = append(fields, "")
		}
		entry := paths[fields[0]]
		if entry.types == nil {
			entry.types = map[string]bool{}
		}
		for _, t := range strings.Split(fields[1], "|") {
			if t != "" {
				entry.types[t] = true
			}
		}
		if len(entry.types) == 0 {
			entry.types["any"] = true
		}
		entry.nullable = entry.nullable || strings.Contains(fields[3], "nullable")
		for _, v := range strings.Split(fields[2], ",") {
			if v != "" {
				entry.values = append(entry.values, v)
			}
		}
		paths[fields[0]] = entry
	}
	return paths
}

// GrammarDescriptor is the descriptor a /v1/models entry carries.
func GrammarDescriptor() []Descriptor {
	return []Descriptor{{
		MediaType: grammarMediaType,
		Digest:    grammarDigest,
		Size:      grammarSize,
		URLs:      []string{grammarURL},
	}}
}

// CheckDescribedby returns the warnings for a describedby extension: keys outside the grammar, or
// values outside an enum. It never panics and never returns an error.
func CheckDescribedby(describedby []Descriptor) []Warning {
	raw, err := json.Marshal(describedby)
	if err != nil {
		return []Warning{{Path: "describedby", Message: fmt.Sprintf("not checked: %v", err)}}
	}
	var document any
	if err := json.Unmarshal(raw, &document); err != nil {
		return []Warning{{Path: "describedby", Message: fmt.Sprintf("not checked: %v", err)}}
	}
	return CheckGrammar(document, "describedby")
}

// CheckGrammar returns the warnings for any document against the grammar, root included. It is the
// same walk a describedby extension gets, for a host that holds a facts document.
func CheckGrammar(document any, root string) []Warning {
	var warnings []Warning
	walkGrammar(document, root, root, &warnings)
	return warnings
}

// CheckModel logs a warning per key outside the grammar in one model entry's describedby.
func CheckModel(m Model) {
	for _, warning := range CheckDescribedby(m.Describedby) {
		slog.Warn("models-metadata", "model", m.Id, "path", warning.Path, "message", warning.Message)
	}
}

func walkGrammar(value any, doc, grammarPath string, warnings *[]Warning) {
	if entry, ok := grammarPaths[grammarPath]; ok {
		if value == nil {
			if !entry.nullable {
				*warnings = append(*warnings, Warning{Path: doc, Message: "null where a value is expected"})
			}
			return
		}
		got := grammarType(value)
		if !entry.types["any"] && !entry.types[got] && !(got == "integer" && entry.types["number"]) {
			*warnings = append(*warnings, Warning{Path: doc, Message: fmt.Sprintf("expected %s, got %s", grammarTypeNames(entry.types), got)})
			return
		}
		if len(entry.values) > 0 {
			if text, ok := value.(string); ok {
				allowed := false
				for _, candidate := range entry.values {
					allowed = allowed || candidate == text
				}
				if !allowed {
					*warnings = append(*warnings, Warning{Path: doc, Message: fmt.Sprintf("value %q is not one of %v", text, entry.values)})
				}
			}
		}
	}

	switch typed := value.(type) {
	case []any:
		for _, item := range typed {
			walkGrammar(item, doc, grammarPath, warnings)
		}
	case map[string]any:
		for key, child := range typed {
			if strings.HasPrefix(key, "x-") {
				continue
			}
			docChild := grammarJoin(doc, key)
			grammarChild := grammarJoin(grammarPath, key)
			if _, ok := grammarPaths[grammarChild]; ok {
				walkGrammar(child, docChild, grammarChild, warnings)
			} else if _, ok := grammarPaths[grammarPath+".*"]; ok {
				walkGrammar(child, docChild, grammarPath+".*", warnings)
			} else {
				*warnings = append(*warnings, Warning{Path: docChild, Message: "unknown member (not in models-metadata v0)"})
			}
		}
	}
}

func grammarJoin(prefix, key string) string {
	if prefix == "" {
		return key
	}
	return prefix + "." + key
}

func grammarType(value any) string {
	switch typed := value.(type) {
	case nil:
		return "null"
	case bool:
		return "boolean"
	case string:
		return "string"
	case json.Number:
		if _, err := typed.Int64(); err == nil {
			return "integer"
		}
		return "number"
	case float64:
		if typed == float64(int64(typed)) {
			return "integer"
		}
		return "number"
	case []any:
		return "array"
	default:
		return "object"
	}
}

func grammarTypeNames(types map[string]bool) string {
	names := make([]string, 0, len(types))
	for name := range types {
		names = append(names, name)
	}
	return strings.Join(names, " or ")
}
