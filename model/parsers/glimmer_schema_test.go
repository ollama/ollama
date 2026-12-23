package parsers

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/renderers"
)

func glimmerSchemaTool(t *testing.T, schema string) api.Tool {
	t.Helper()
	tool := api.Tool{Type: "function", Function: api.ToolFunction{Name: "lookup"}}
	if err := json.Unmarshal([]byte(schema), &tool.Function.Parameters); err != nil {
		t.Fatal(err)
	}
	return tool
}

func checkGlimmerArgs(t *testing.T, cache *glimmerSchemas, tool api.Tool, values []glimmerArgument, want string) {
	t.Helper()
	args, err := cache.arguments(tool.Function, values)
	got := args.String()
	if err != nil {
		got = err.Error()
	}
	if got != want {
		t.Errorf("got %.240s (len=%d), want %.240s (len=%d)", got, len(got), want, len(want))
	}
}

func TestGlimmerSchemaNonfinite(t *testing.T) {
	for _, tc := range []struct{ value, want string }{
		{`{"id":1e30}`, `{"q":{"id":1e+30}}`},
		{`{"id":1e400}`, `Tool 'lookup' returned invalid arguments`},
		{`[NaN]`, `Tool 'lookup' returned invalid arguments`},
		{`[Infinity,-Infinity]`, `Tool 'lookup' returned invalid arguments`},
		{`["NaN","Infinity"]`, `{"q":["NaN","Infinity"]}`},
		{`[1e400]x`, `{"q":"[1e400]x"}`},
		{`1e400`, `{"q":"1e400"}`},
		{`-Infinity`, `{"q":"-Infinity"}`},
	} {
		checkGlimmerArgs(t, newGlimmerSchemas(), glimmerSchemaTool(t, `{}`), []glimmerArgument{{"q", tc.value}}, tc.want)
	}
	checkGlimmerArgs(t, newGlimmerSchemas(), glimmerSchemaTool(t, `{"properties":{"q":{"type":"string"}}}`), []glimmerArgument{{"q", `{"id":1e400}`}}, `{"q":"{\"id\":1e400}"}`)
}

func TestGlimmerSchemaNumbers(t *testing.T) {
	tool := glimmerSchemaTool(t, `{"properties":{"q":{"type":"integer"}}}`)
	for _, r := range []struct{ raw, want string }{
		{`-0`, `0`}, {`-0.0`, `-0.0`}, {`1e1`, `10.0`}, {`1e-500`, `0.0`}, {`-.00`, `-0.0`}, {`+010`, `10`},
		{strings.Repeat("0", 4301), ``}, {strings.Repeat("8", 4300), strings.Repeat("8", 4300)},
	} {
		want := `{"q":` + r.want + `}`
		if r.want == "" {
			want = `Tool 'lookup' arguments violate 'type' at /q`
		}
		checkGlimmerArgs(t, newGlimmerSchemas(), tool, []glimmerArgument{{"q", r.raw}}, want)
	}
}

var glimmerTestDrafts = []string{"http://json-schema.org/draft-07/schema#", "https://json-schema.org/draft/2019-09/schema", "https://json-schema.org/draft/2020-12/schema"}

func TestGlimmerSchemaPatterns(t *testing.T) {
	for _, draft := range glimmerTestDrafts {
		t.Run(draft, func(t *testing.T) {
			for _, tc := range []struct {
				pattern, value string
				valid          bool
			}{
				{`^ab$`, "ab", true}, {`^(?=ab)ab$`, "ab", true}, {`^(?=ab)ab$`, "ax", false},
				{`(?<=x)y`, "xyz", true}, {`^\p{L}+$`, "é東京", true}, {`^(?<year>\d{4})$`, "2026", true},
				{`^\d+$`, "１２３", true}, {`^\d+$`, "123", true}, {`^\d+$`, "z", false},
				{`\A(?P<x>\w+)(?P=x)\Z`, "éé", true}, {`(?i)^a$`, "A", true}, {`^ab$`, "ab\n", true}, {`ab\Z`, "ab\n", false},
				{`(?ai)^[[:lower:]]+$`, "A", true}, {`(?ai)^[[:lower:]]+$`, "a", true}, {`(?ai)^[[:lower:]]+$`, "K", true},
				{`(?ai)^[[:upper:]]+$`, "A", true}, {`(?ai)^[[:upper:]]+$`, "a", true}, {`(?ai)^[[:upper:]]+$`, "K", true},
			} {
				p, _ := json.Marshal(tc.pattern)
				value, _ := json.Marshal(tc.value)
				prefix := `{"$schema":"` + draft + `",`
				schema := prefix + `"properties":{"q":{"type":"string","pattern":` + string(p) + `}}}`
				want := `{"q":` + string(value) + `}`
				if !tc.valid {
					want = `Tool 'lookup' arguments violate 'pattern' at /q`
				}
				checkGlimmerArgs(t, newGlimmerSchemas(), glimmerSchemaTool(t, schema), []glimmerArgument{{"q", tc.value}}, want)
				if !tc.valid {
					continue
				}
				for _, extra := range []string{"additionalProperties", "unevaluatedProperties"} {
					schema := prefix + `"patternProperties":{` + string(p) + `:{"type":"string"}},"` + extra + `":false}`
					checkGlimmerArgs(t, newGlimmerSchemas(), glimmerSchemaTool(t, schema), []glimmerArgument{{tc.value, "13"}}, `{`+string(value)+`:"13"}`)
				}
			}
		})
	}
}

// VERSION0 is common to all drafts. Pair each acceptance with a nearby
// rejection so a skipped pattern check cannot pass the test.
func TestGlimmerSchemaPatternDialect(t *testing.T) {
	for _, tc := range []struct{ pattern, match, miss string }{
		{`^[0-9]+$`, "123", "["},
		{`^[[:digit:]]+$`, "123", "["},
		{`^[[:ascii:]]+$`, "word", "café"},
		{`^[x[:^digit:]]+$`, "x３", "x3"},
		{`^[[:alpha:][:digit:]]+$`, "Σ2", "Σ!"},
		{`^[^[:punct:]]+$`, "Ⓐ", "$"},
		{`^[][:alpha:]^]+$`, "]é^", "!"},
		{`^[\h]+$`, "\t", "\n"},
		{`^\h+$`, " \u00a0\u3000", "\n"},
		{`^\b\w+\b$`, "Ⅳ", "!"},
		{`^(?#use \b)foo$`, "foo", "bar"},
		{`^(?#ignore \) or \b)foo$`, "foo", "bar"},
		{"(?x)^ # (?a)\n\\w+$", "é", "!"},
		{"(?x:^ # (?a)\n\\w+$)", "é", "!"},
		{`^(?x:\#)#[#]\w$`, "###é", "###!"},
		{`(?x)^(?-x:#)\w$`, "#é", "#!"},
		{`(?a)^\w+$`, "John", "café"},
		{`(?a)(?a)^\w+$`, "A", "é"},
		{`(?a)(?u:^\w+$)`, "é", "!"},
		{`(?u)(?a:^\w+$)`, "A", "é"},
		{`(?a)^\b\w+\b`, "abcé", "éabc"},
		{`^(?a:(?P<w>\w)\w)\w$`, "abé", "aéx"},
		{`(?ai)^\d\s[\w]\h$`, "5\vA ", "5\vK "},
		{`(?ai)^k$`, "K", "K"},
		{`(?ai)^\x6b$`, "K", "K"},
		{`(?i)^\x6b$`, "K", "!"},
		{`(?ai)^[a-z-]+$`, "K-", "K-"},
		{`(?ai)^[a-z\-]+$`, "K-", "K-"},
		{`(?ai)^[^a-z\-]+$`, "K", "K"},
		{`(?ai)^[a-z\.\\]+\d\s$`, "K.\\3 ", "K.\\3 "},
		{`(?ai)^[a-z]+$`, "K", "K"},
		{`(?ai)^[a-z!]+$`, "K!", "K!"},
		{`(?ai)^[^a-z]+$`, "K", "K"},
		{`(?ai)^(?P<key>k)\g<key>$`, "Kk", "Kk"},
		{`^(?ai:k)k$`, "Kk", "KK"},
		{`(?i)^k$`, "K", "!"},
		{`(?ai)^[[:lower:]]+$`, "Aa", "AA"},
		{`(?ai)^[[:upper:]]+$`, "aA", "aa"},
		{"(?aix)^ # (?u)\n[[:lower:]]+$", "K", "!"},
		{`(?ai)^[[:lower:]]?$`, "k", "K"},
		{`^(?ai:[[:lower:]]+)$`, "AA", "!"},
		{`(?ai)[[:lower:]]+$`, "a", "A"},
		{`(?ai)[[:upper:]]+$`, "A", "a"},
		{`(?a)^\W\D\S$`, "é５！", "é5！"},
		{`(?a)^\p{L}\P{L}$`, "A猫", "猫A"},
	} {
		t.Run(tc.pattern, func(t *testing.T) {
			pattern, _ := json.Marshal(tc.pattern)
			tool := glimmerSchemaTool(t, `{"properties":{"q":{"type":"string","pattern":`+string(pattern)+`}}}`)
			value, _ := json.Marshal(tc.match)
			cache := newGlimmerSchemas()
			checkGlimmerArgs(t, cache, tool, []glimmerArgument{{"q", tc.match}}, `{"q":`+string(value)+`}`)
			checkGlimmerArgs(t, cache, tool, []glimmerArgument{{"q", tc.miss}}, `Tool 'lookup' arguments violate 'pattern' at /q`)
		})
	}
}

const glimmerBadSchema = "Invalid or unsupported tool schema: "

func TestGlimmerSchemaAdmission(t *testing.T) {
	for _, tc := range []struct{ schema, want string }{
		{`null`, ``}, {`{}`, ``}, {`{"required":[]}`, ``},
		{`{"type":"","properties":null}`, `None is not of type 'object'`},
		{`{"properties":{"q":{"type":"nope"}}}`, `'nope' is not valid under any of the given schemas`},
		{`{"required":["a","a"]}`, `['a', 'a'] has non-unique elements`},
		{`{"pattern":"["}`, `unterminated character set at position 1`},
		{`{"pattern":"(?a)(?u)^\\w+$"}`, `ASCII, LOCALE and UNICODE flags are mutually incompatible`},
		{`{"pattern":"(?u)(?a)^\\w+$"}`, `ASCII, LOCALE and UNICODE flags are mutually incompatible`},
		{`{"patternProperties":{"(":{}}}`, `missing ) at position 1`},
		{`{"$schema":"http://json-schema.org/draft-06/schema#"}`, `supported JSON Schema drafts are 7, 2019-09 and 2020-12`},
		{`{"$schema":"https://json-schema.org/draft-07/schema#"}`, `supported JSON Schema drafts are 7, 2019-09 and 2020-12`},
		{`{"$id":"https://example.invalid/tool","properties":{"q":{"$id":"https://example.invalid/nested"}}}`, `nested schema identifiers and dialect changes are unsupported`},
		{`{"$defs":{"q":{"$schema":"http://json-schema.org/draft-07/schema#"}}}`, `nested schema identifiers and dialect changes are unsupported`},
		{`{"$recursiveRef":"#"}`, `dynamic and recursive references are unsupported`},
		{`{"$dynamicRef":"#"}`, `dynamic and recursive references are unsupported`},
		{`{"$defs":{"unused":{"$ref":"file:///not-readable"}}}`, `tool schema references must be local fragments`},
		{`{"properties":{"q":{"$ref":"https://example.invalid/x"}}}`, `tool schema references must be local fragments`},
		{`{"properties":{"q":{"$ref":"#/$defs/missing"}}}`, `'/$defs/missing' does not exist within {'properties': {'q': {'$ref': '#/$defs/missing'}}}`},
		{`{"description":"text","$ref":"#/description"}`, `tool schema reference must point to a schema`},
		{`{"$ref":"#"}`, `tool schema contains a non-descending reference cycle`},
		{`{"$defs":{"a":{"if":{"$ref":"#/$defs/a"}}}}`, `tool schema contains a non-descending reference cycle`},
		{`{"properties":{"q":{"$ref":"#"}}}`, ``},
		{`{"properties":{"q":false}}`, ``},
	} {
		t.Run(tc.schema, func(t *testing.T) {
			want := "{}"
			if tc.want != "" {
				want = glimmerBadSchema + tc.want
			}
			checkGlimmerArgs(t, newGlimmerSchemas(), glimmerSchemaTool(t, tc.schema), nil, want)
		})
	}
}

func TestGlimmerSchemaReferences(t *testing.T) {
	for _, draft := range glimmerTestDrafts {
		prefix := `{"$schema":"` + draft + `","$id":"https://example.invalid/tool","definitions":{"a/b~":{"type":"string","$anchor":"key"}},"properties":{"q":{"$ref":"`
		for _, ref := range []string{"#/definitions/a~1b~0", "#key"} {
			if draft == glimmerTestDrafts[0] && ref == "#key" {
				continue
			}
			tool := glimmerSchemaTool(t, prefix+ref+`"}}}`)
			checkGlimmerArgs(t, newGlimmerSchemas(), tool, []glimmerArgument{{"q", "123"}}, `{"q":"123"}`)
		}
		want := `Tool 'lookup' arguments violate 'maxLength' at /q`
		if draft == glimmerTestDrafts[0] {
			want = `{"q":"abc"}`
		}
		tool := glimmerSchemaTool(t, prefix+`#/definitions/a~1b~0","maxLength":2}}}`)
		checkGlimmerArgs(t, newGlimmerSchemas(), tool, []glimmerArgument{{"q", "abc"}}, want)
	}
	tool := glimmerSchemaTool(t, `{"properties":{"q":{"enum":[9007199254740993]}}}`)
	checkGlimmerArgs(t, newGlimmerSchemas(), tool, []glimmerArgument{{"q", "9007199254740993"}}, `{"q":9007199254740993}`)
	checkGlimmerArgs(t, newGlimmerSchemas(), tool, []glimmerArgument{{"q", "9007199254740992"}}, `Tool 'lookup' arguments violate 'enum' at /q`)
}

func TestGlimmerSchemaPreflightBudget(t *testing.T) {
	for _, tc := range []struct {
		schema string
		cost   int
	}{
		{`{}`, 26}, {`{"required":[]}`, 27}, {`{"properties":{"q":{"type":"string"}}}`, 62},
		{`{"patternProperties":{"a":{"type":"string"}},"additionalProperties":false}`, 48},
		{`{"properties":{"x":{"anyOf":[{"type":"string"},{"type":"null"}]}}}`, 84},
		{`{"if":{"required":["q"]},"then":{"properties":{"q":{"type":"string"}}}}`, 317},
		{`{"dependentSchemas":{"q":{"properties":{"q":{"type":"string"}}}}}`, 96},
		{`{"$defs":{"a":{"properties":{"q":{"type":"string"}}}},"$ref":"#/$defs/a","unevaluatedProperties":false}`, 115},
	} {
		cache := newGlimmerSchemas()
		tool := glimmerSchemaTool(t, tc.schema)
		if err := cache.prepare([]api.Tool{tool}); err != nil {
			t.Fatal(err)
		}
		if got := 65536 - cache.admission.remaining; got != tc.cost {
			t.Errorf("%s: cost %d, want %d", tc.schema, got, tc.cost)
		}
		for range 2 {
			_, _ = cache.arguments(tool.Function, nil)
		}
		if got := 65536 - cache.admission.remaining; got != tc.cost {
			t.Errorf("after invocation: cost %d, want %d", got, tc.cost)
		}
	}
	unused := glimmerSchemaTool(t, `{"$ref":"https://example.invalid/"}`)
	unused.Function.Name = "unused"
	if err := ValidateGlimmerTools([]api.Tool{glimmerSchemaTool(t, `{}`), unused}); err == nil || err.Error() != glimmerBadSchema+"tool schema references must be local fragments" {
		t.Errorf("unused active tool: %v", err)
	}
	if err := ValidateGlimmerTools(nil); err != nil {
		t.Fatal(err)
	}
}

func TestGlimmerSchemaLimits(t *testing.T) {
	check := func(schema, want string, extra bool) {
		t.Helper()
		tools := []api.Tool{glimmerSchemaTool(t, schema)}
		if extra {
			tools = append(tools, glimmerSchemaTool(t, `{}`))
			tools[1].Function.Name = "second"
		}
		err := ValidateGlimmerTools(tools)
		got := ""
		if err != nil {
			got = err.Error()
		}
		if want != "" {
			want = glimmerBadSchema + want
		}
		if got != want {
			t.Errorf("%.30s (len %d) extra=%v: got %v, want %v", schema, len(schema), extra, got, want)
		}
	}
	for _, n := range []int{1022, 1023, 1024} {
		want := ""
		if n > 1023 {
			want = "tool schema exceeds 1023 coercion alternatives"
		}
		check(`{"anyOf":[`+strings.Repeat("true,", n-1)+`true]}`, want, false)
	}
	for _, n := range []int{4095, 4096, 4097} {
		want := ""
		if n > 4096 {
			want = "tool schema exceeds 4096 expanded schema nodes"
		}
		check(`{"properties":{"q":{"allOf":[`+strings.Repeat(`{"type":"string"},`, n-3)+`{"type":"string"}]}}}`, want, false)
	}
	const visits = "tool schemas exceed the request-wide budget of 65536 work visits"
	const projection = "tool schemas exceed the request-wide budget of 65536 visits during coercion work"
	for _, tc := range []struct {
		n     int
		extra bool
		want  string
	}{{65508, false, ""}, {65509, false, ""}, {65510, false, projection}, {65535, false, visits}, {65509, true, visits}, {65508, true, projection}, {65483, true, ""}} {
		check(`{"examples":[`+strings.Repeat("0,", tc.n-1)+`0]}`, tc.want, tc.extra)
	}
	check(`{"allOf":[`+strings.Repeat(`{"anyOf":[{},{}]},`, 9)+`{"anyOf":[{},{}]}]}`, "tool schema exceeds 1023 coercion alternatives", false)
}

func TestGlimmerSchemaOrderedJSON(t *testing.T) {
	for _, tc := range []struct{ raw, want string }{
		{`{"z":9007199254740993,"a":[10.0,"< & >"]}`, `{"q":{"z":9007199254740993,"a":[10.0,"\u003c \u0026 \u003e"]}}`},
		{`{"b":1,"a":2,"b":3}`, `{"q":{"b":3,"a":2}}`},
		{`[{"y":1.0,"x":10e-1},{"b":1e400,"a":2,"b":3}]`, `{"q":[{"y":1.0,"x":1.0},{"b":3,"a":2}]}`},
		{`{"z":1,"a":2}x`, `{"q":"{\"z\":1,\"a\":2}x"}`},
	} {
		checkGlimmerArgs(t, newGlimmerSchemas(), glimmerSchemaTool(t, `{}`), []glimmerArgument{{"q", tc.raw}}, tc.want)
	}
}

func TestGlimmerSchemaDeepJSON(t *testing.T) {
	// CPython 3.14.9 in the staged service accepts the upstream 10,000-array
	// probe. Its older test's expected RecursionError doesn't apply here.
	tool := glimmerSchemaTool(t, `{"properties":{"q":{"type":"array"}}}`)
	for _, n := range []int{9999, 10000, 10001} {
		raw := strings.Repeat("[", n) + "0" + strings.Repeat("]", n)
		checkGlimmerArgs(t, newGlimmerSchemas(), tool, []glimmerArgument{{"q", raw}}, `{"q":`+raw+`}`)
	}
}

// Exact costs and first errors measured with the pinned ToolSchema and
// ToolOutputBudget. In particular an invalid attempt does not refund visits.
func TestGlimmerSchemaValidationVisits(t *testing.T) {
	for _, tc := range []struct {
		schema            string
		values            []glimmerArgument
		want              string
		preflight, output int
	}{
		{`{"properties":{"q":{"type":"integer"},"a":{"type":"integer"}}}`, []glimmerArgument{{`a`, `bad`}, {`q`, `bad`}}, `Tool 'lookup' arguments violate 'type' at /q`, 97, 54},
		{`{"properties":{"q":{"maxLength":2,"pattern":"xyz"}}}`, []glimmerArgument{{`q`, `abc`}}, `Tool 'lookup' arguments violate 'maxLength' at /q`, 63, 37},
		{`{"properties":{"q":{"pattern":"xyz","maxLength":2}}}`, []glimmerArgument{{`q`, `abc`}}, `Tool 'lookup' arguments violate 'pattern' at /q`, 63, 39},
		{`{"properties":{"q":{"type":"array","items":{"type":"string"}}}}`, []glimmerArgument{{`q`, `["a","b"]`}}, `{"q":["a","b"]}`, 64, 14},
		{`{"properties":{"q":{"enum":[true,1,2.0,"abcd"]}}}`, []glimmerArgument{{`q`, `2`}}, `{"q":2}`, 66, 20},
		{`{"properties":{"q":{"const":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}}}`, []glimmerArgument{{`q`, `xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx`}}, `{"q":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}`, 62, 17},
		{`{"properties":{"q":{"uniqueItems":true}}}`, []glimmerArgument{{`q`, `[{"x":[1],"y":true},{"y":true,"x":[1.0]}]`}}, `Tool 'lookup' arguments violate 'uniqueItems' at /q`, 62, 65},
		{`{"properties":{"q":{"uniqueItems":true}}}`, []glimmerArgument{{`q`, `[true,1,0,false]`}}, `{"q":[true,1,0,false]}`, 62, 17},
		{`{"properties":{"q":{"multipleOf":0.1}}}`, []glimmerArgument{{`q`, `0.3`}}, `Tool 'lookup' arguments violate 'multipleOf' at /q`, 62, 25},
		{`{"properties":{"q":{"type":"string","pattern":"^ab$"}}}`, []glimmerArgument{{`q`, `ab`}}, `{"q":"ab"}`, 63, 13},
		{`{"properties":{"q":{"type":"string","pattern":"^ab$"}}}`, []glimmerArgument{{`q`, `ac`}}, `Tool 'lookup' arguments violate 'pattern' at /q`, 63, 51},
		{`{"properties":{"q":{"type":"string","pattern":"^ab$"}}}`, []glimmerArgument{{`q`, `12`}}, `Tool 'lookup' arguments violate 'type' at /q`, 63, 35},
		{`{"properties":{"q":{"type":"array","contains":{"type":"integer"},"minContains":2}}}`, []glimmerArgument{{`q`, `["a",2]`}}, `Tool 'lookup' arguments violate 'minContains' at /q`, 65, 35},
		{`{"properties":{"q":{"prefixItems":[{"type":"string"}],"unevaluatedItems":false}}}`, []glimmerArgument{{`q`, `["a",2]`}}, `Tool 'lookup' arguments violate 'unevaluatedItems' at /q`, 65, 33},
		{`{"if":{"required":["q"]},"then":{"properties":{"q":{"type":"string"}}}}`, []glimmerArgument{{`q`, `123`}}, `{"q":"123"}`, 317, 57},
		{`{"dependentSchemas":{"q":{"properties":{"q":{"type":"string"}}}}}`, []glimmerArgument{{`q`, `123`}}, `{"q":"123"}`, 96, 35},
		{`{"$defs":{"a":{"properties":{"q":{"type":"string"}}}},"$ref":"#/$defs/a","unevaluatedProperties":false}`, []glimmerArgument{{`q`, `123`}}, `{"q":"123"}`, 115, 16},
		{`{"additionalProperties":false}`, []glimmerArgument{{`q`, `1`}}, `Tool 'lookup' arguments violate None at /`, 37, 23},
		{`{"properties":{"q":{"type":"object","properties":{"a":false}}}}`, []glimmerArgument{{`q`, `{"a":1}`}}, `Tool 'lookup' arguments violate None at /q`, 87, 29},
		{`{"properties":{"q":{"type":"object","propertyNames":{"pattern":"^k"}}}}`, []glimmerArgument{{`q`, `{"a":1}`}}, `Tool 'lookup' arguments violate 'pattern' at /q`, 64, 33},
		{`{"oneOf":[{"properties":{"q":{"type":"integer"},"k":{"const":"n"}}},{"properties":{"q":{"type":"string"},"k":{"const":"s"}}}]}`, []glimmerArgument{{`k`, `n`}, {`q`, `123`}}, `{"k":"n","q":123}`, 331, 95},
		{`{"anyOf":[{"properties":{"q":{"type":"integer"},"k":{"const":"n"}}},{"properties":{"q":{"type":"string"},"k":{"const":"s"}}}]}`, []glimmerArgument{{`k`, `n`}, {`q`, `123`}}, `{"k":"n","q":123}`, 331, 93},
		{`{"$schema":"http://json-schema.org/draft-07/schema#","patternProperties":{"^q$":{"type":"string"}},"additionalProperties":false,"unevaluatedProperties":false}`, []glimmerArgument{{`q`, `123`}}, `{"q":"123"}`, 50, 13},
		{`{"$schema":"http://json-schema.org/draft-07/schema#","properties":{"q":{"type":"string"}},"unevaluatedProperties":false}`, []glimmerArgument{{`y`, `123`}}, `{"y":123}`, 64, 6},
		{`{"$schema":"https://json-schema.org/draft/2019-09/schema","patternProperties":{"^q$":{"type":"string"}},"additionalProperties":false,"unevaluatedProperties":false}`, []glimmerArgument{{`q`, `123`}}, `{"q":"123"}`, 50, 16},
		{`{"$schema":"https://json-schema.org/draft/2019-09/schema","properties":{"q":{"type":"string"}},"unevaluatedProperties":false}`, []glimmerArgument{{`y`, `123`}}, `Tool 'lookup' arguments violate None at /`, 64, 23},
		{`{"$schema":"https://json-schema.org/draft/2020-12/schema","patternProperties":{"^q$":{"type":"string"}},"additionalProperties":false,"unevaluatedProperties":false}`, []glimmerArgument{{`q`, `123`}}, `{"q":"123"}`, 50, 16},
		{`{"$schema":"https://json-schema.org/draft/2020-12/schema","properties":{"q":{"type":"string"}},"unevaluatedProperties":false}`, []glimmerArgument{{`y`, `123`}}, `Tool 'lookup' arguments violate None at /`, 64, 23},
	} {
		t.Run(tc.schema, func(t *testing.T) {
			cache := newGlimmerSchemas()
			checkGlimmerArgs(t, cache, glimmerSchemaTool(t, tc.schema), tc.values, tc.want)
			if pre, out := 65536-cache.admission.remaining, 65536-cache.output.remaining; pre != tc.preflight || out != tc.output {
				t.Errorf("spent %d / %d visits, want %d / %d", pre, out, tc.preflight, tc.output)
			}
		})
	}
}

func TestGlimmerSchemaOutputBudget(t *testing.T) {
	const exhausted = "Tool argument processing exceeded its traversal budget"
	tool := glimmerSchemaTool(t, `{"properties":{"q":{"type":"array","items":{"type":"string"}}}}`)
	raw := `[` + strings.Repeat(`"ok",`, 8999) + `"ok"]`
	cache := newGlimmerSchemas()
	for i := range 4 {
		want := `{"q":` + raw + `}`
		if i == 3 {
			want = exhausted
		}
		checkGlimmerArgs(t, cache, tool, []glimmerArgument{{"q", raw}}, want)
	}
	for _, n := range []int{65530, 65531, 65532} {
		raw := `[` + strings.Repeat(`0,`, n-1) + `0]`
		want := `{"q":` + raw + `}`
		if n > 65531 {
			want = exhausted
		}
		checkGlimmerArgs(t, newGlimmerSchemas(), glimmerSchemaTool(t, `{}`), []glimmerArgument{{"q", raw}}, want)
	}
}

func TestGlimmerSchemaNameError(t *testing.T) {
	tool := glimmerSchemaTool(t, `{"required":["q"]}`)
	tool.Function.Name = "can't\\x"
	checkGlimmerArgs(t, newGlimmerSchemas(), tool, nil, `Tool "can't\\x" arguments violate 'required' at /`)
}

const glimmerTestTimeout = "Tool regex validation exceeded its 100 ms budget"

func TestGlimmerSchemaRegexDeadline(t *testing.T) {
	for _, draft := range glimmerTestDrafts {
		for _, schema := range []string{
			`"properties":{"q":{"pattern":"a"}}`,
			`"properties":{"q":{"type":"string","pattern":"a"}}`,
			`"patternProperties":{"^q$":{"type":"string"}}`,
			`"additionalProperties":false,"patternProperties":{"^q$":true}`,
			`"allOf":[{"patternProperties":{"^q$":true}}],"unevaluatedProperties":false`,
			`"definitions":{"a":{"pattern":"a"}},"properties":{"q":{"$ref":"#/definitions/a"}}`,
		} {
			tool := glimmerSchemaTool(t, `{"$schema":"`+draft+`",`+schema+`}`)
			cache := newGlimmerSchemas()
			cache.output.regex = 0
			cache.admission.regex = 0
			if err := cache.prepare([]api.Tool{tool}); err != nil {
				t.Fatal(err)
			}
			checkGlimmerArgs(t, cache, tool, []glimmerArgument{{"q", "a"}}, glimmerTestTimeout)
		}
	}
	cache := newGlimmerSchemas()
	now := time.Time{}
	cache.output.now = func() time.Time { now = now.Add(50 * time.Millisecond); return now }
	tool := glimmerSchemaTool(t, `{"properties":{"q":{"pattern":"a"}}}`)
	for _, want := range []string{`{"q":"a"}`, `{"q":"a"}`, glimmerTestTimeout} {
		checkGlimmerArgs(t, cache, tool, []glimmerArgument{{"q", "a"}}, want)
	}
}

func TestGlimmerSchemaRegexInterrupted(t *testing.T) {
	tool := glimmerSchemaTool(t, `{"properties":{"q":{"type":"string","pattern":"^(a|a)*$"}}}`)
	cache := newGlimmerSchemas()
	checkGlimmerArgs(t, cache, tool, []glimmerArgument{{"q", "aaa"}}, `{"q":"aaa"}`)
	start := time.Now()
	checkGlimmerArgs(t, cache, tool, []glimmerArgument{{"q", strings.Repeat("a", 100) + "b"}}, glimmerTestTimeout)
	if took := time.Since(start); took > 2*time.Second {
		t.Fatalf("work did not stop: %s", took)
	}
}

func TestGlimmerSchemaDraft7Meta(t *testing.T) {
	const prefix = `{"$schema":"http://json-schema.org/draft-07/schema#",`
	for _, tc := range []struct{ schema, want string }{
		{`"enum":[]}`, "Tool 'lookup' arguments violate 'enum' at /"},
		{`"properties":{"q":{"enum":[1,1]}}}`, `{"q":1}`},
		{`"type":"","properties":null}`, glimmerBadSchema + "None is not of type 'object'"},
		{`"type":"integer","properties":null}`, glimmerBadSchema + "None is not of type 'object'"},
	} {
		checkGlimmerArgs(t, newGlimmerSchemas(), glimmerSchemaTool(t, prefix+tc.schema), []glimmerArgument{{"q", "1"}}, tc.want)
	}
}

func TestGlimmerSchemaLocalNonstandardResource(t *testing.T) {
	tool := glimmerSchemaTool(t, `{"$ref":"#/custom","custom":{"properties":{"q":{"type":"string","pattern":"abc"}}}}`)
	checkGlimmerArgs(t, newGlimmerSchemas(), tool, []glimmerArgument{{"q", "abc"}}, `{"q":"abc"}`)
	checkGlimmerArgs(t, newGlimmerSchemas(), tool, []glimmerArgument{{"q", "def"}}, `Tool 'lookup' arguments violate 'pattern' at /q`)
}

func TestGlimmerSchemaLastDeclaration(t *testing.T) {
	good, bad := glimmerSchemaTool(t, `{"properties":{"q":{"type":"string"}}}`), glimmerSchemaTool(t, `{"pattern":"["}`)
	cache := newGlimmerSchemas()
	if err := cache.prepare([]api.Tool{bad, good}); err != nil {
		t.Errorf("overridden declaration: %v", err)
	}
	if err := ValidateGlimmerTools([]api.Tool{good, bad}); err == nil || err.Error() != glimmerBadSchema+"unterminated character set at position 1" {
		t.Errorf("expected active bad declaration, got %v", err)
	}
}

func TestGlimmerSchemaMalformedConstants(t *testing.T) {
	tool := glimmerSchemaTool(t, `{}`)
	for _, s := range []string{`[NaN0]`, `[Infinity0]`, `[-Infinity0]`, `[+Infinity]`, `[-NaN]`, `[NaN.0]`, `[NaNe+1]`} {
		checkGlimmerArgs(t, newGlimmerSchemas(), tool, []glimmerArgument{{"q", s}}, `{"q":"`+s+`"}`)
	}
	checkGlimmerArgs(t, newGlimmerSchemas(), tool, []glimmerArgument{{"q", `[NaN,1]`}}, `Tool 'lookup' returned invalid arguments`)
}

func TestGlimmerSchemaAlternateDependencySyntax(t *testing.T) {
	// Coercion considers both dependency spellings, even when the selected
	// dialect does not use one of them during ordinary validation.
	for _, tc := range []struct {
		raw  string
		cost int
	}{
		{`{"dependencies":{"q":{"$ref":"#"}}}`, 103},
		{`{"dependencies":{"q":{"$ref":"#/definitions/text"}},"definitions":{"text":{"properties":{"q":{"type":"string"}}}}}`, 136},
		{`{"$schema":"http://json-schema.org/draft-07/schema#","dependentSchemas":{"q":{"$ref":"#"}}}`, 68},
	} {
		cache := newGlimmerSchemas()
		tool := glimmerSchemaTool(t, tc.raw)
		checkGlimmerArgs(t, cache, tool, []glimmerArgument{{"q", "123"}}, `{"q":123}`)
		if spent := 65536 - cache.admission.remaining; spent != tc.cost {
			t.Errorf("%s: spent %d, want %d", tc.raw, spent, tc.cost)
		}
	}
	tool := glimmerSchemaTool(t, `{"dependencies":{"q":{"$ref":"http://example.invalid"}}}`)
	if err := ValidateGlimmerTools([]api.Tool{tool}); err == nil || err.Error() != glimmerBadSchema+"tool schema references must be local fragments" {
		t.Errorf("got %v", err)
	}
}

func TestGlimmerSchemaNamedCaptures(t *testing.T) {
	for _, pattern := range []string{`^(?<left>a)(b)\1\2$`, `^(?P<left>a)(b)\g<left>\2$`, `(?V0)^(a)(b)\1\2$`} {
		pat, _ := json.Marshal(pattern)
		tool := glimmerSchemaTool(t, `{"properties":{"q":{"type":"string","pattern":`+string(pat)+`}}}`)
		checkGlimmerArgs(t, newGlimmerSchemas(), tool, []glimmerArgument{{"q", "abab"}}, `{"q":"abab"}`)
		checkGlimmerArgs(t, newGlimmerSchemas(), tool, []glimmerArgument{{"q", "abba"}}, `Tool 'lookup' arguments violate 'pattern' at /q`)
	}
}

func TestGlimmerSchemaAtomicCalls(t *testing.T) {
	const first = `{"z":9007199254740993,"a":[10.0,"< & >"]}`
	invoke := func(raw string) string {
		return glimmerTestATEM("lookup.lookup", `<atem:parameter name="q">`+raw+`</atem:parameter>`)
	}
	for _, stream := range []bool{true, false} {
		for _, valid := range []bool{true, false} {
			var p GlimmerParser
			p.Init([]api.Tool{glimmerSchemaTool(t, `{}`)}, nil, nil)
			p.SetResponseMode(stream, "stop")
			second := `{"id":1e30}`
			if !valid {
				second = `{"id":1e400}`
			}
			if content, thinking, calls, err := p.Add(invoke(first)+"\n", false); content != "" || thinking != "" || len(calls) != 0 || err != nil {
				t.Fatalf("early emission: %q %q %v %v", content, thinking, calls, err)
			}
			content, thinking, calls, err := p.Add(invoke(second), true)
			if content != "" || thinking != "" {
				t.Fatalf("leaked text: %q %q", content, thinking)
			}
			if !valid {
				if len(calls) != 0 || err == nil || err.Error() != `Tool 'lookup' returned invalid arguments` {
					t.Fatalf("nonfinite: %v, %v", calls, err)
				}
				continue
			}
			if err != nil || len(calls) != 2 {
				t.Fatalf("valid calls: %v %v", calls, err)
			}
			for i, want := range []string{`{"q": {"z": 9007199254740993, "a": [10.0, "< & >"]}}`, `{"q": {"id": 1e+30}}`} {
				fn := calls[i].Function
				got, err := renderers.PythonJSON(fn.Arguments, 0)
				if err != nil || fn.Name != "lookup" || fn.Index != i || got != want {
					t.Fatalf("call %d: %q %d %s (%v), want %s", i, fn.Name, fn.Index, got, err, want)
				}
			}
		}
	}
}
