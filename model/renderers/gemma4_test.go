package renderers

import (
	"encoding/json"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGemma4RendererPreservesPropertyPatternsAndArrayItemKeywords(t *testing.T) {
	var tool api.Tool
	require.NoError(t, json.Unmarshal([]byte(`{
		"type": "function",
		"function": {
			"name": "record",
			"description": "Record item",
			"parameters": {
				"type": "object",
				"required": ["serial", "entries"],
				"properties": {
					"serial": {
						"type": "string",
						"description": "Serial number",
						"pattern": "^[A-Z]{2}-[0-9]{4}$"
					},
					"config": {
						"type": "object",
						"description": "Config",
						"properties": {
							"code": {
								"type": "string",
								"pattern": "^[a-z]+$"
							}
						}
					},
					"entries": {
						"type": "array",
						"description": "Entries",
						"items": {
							"type": "object",
							"required": ["t"],
							"properties": {
								"t": {
									"type": "string",
									"description": "Thing",
									"enum": ["a", "b"],
									"pattern": "^[ab]$"
								},
								"n": {
									"type": "number",
									"description": "Count"
								}
							}
						}
					}
				}
			}
		}
	}`), &tool))

	got, err := RenderWithRenderer("gemma4", []api.Message{{Role: "user", Content: "Record"}}, []api.Tool{tool}, nil)
	require.NoError(t, err)

	const q = `<|"|>`
	expected := "<bos><|turn>system\n" +
		`<|tool>declaration:record{description:` + q + `Record item` + q + `,parameters:{properties:{` +
		`config:{description:` + q + `Config` + q + `,properties:{code:{pattern:` + q + `^[a-z]+$` + q + `,type:` + q + `STRING` + q + `}},type:` + q + `OBJECT` + q + `},` +
		`entries:{description:` + q + `Entries` + q + `,items:{properties:{n:{description:` + q + `Count` + q + `,type:` + q + `NUMBER` + q + `},t:{description:` + q + `Thing` + q + `,enum:[` + q + `a` + q + `,` + q + `b` + q + `],pattern:` + q + `^[ab]$` + q + `,type:` + q + `STRING` + q + `}},required:[` + q + `t` + q + `],type:` + q + `OBJECT` + q + `},type:` + q + `ARRAY` + q + `},` +
		`serial:{description:` + q + `Serial number` + q + `,pattern:` + q + `^[A-Z]{2}-[0-9]{4}$` + q + `,type:` + q + `STRING` + q + `}},` +
		`required:[` + q + `serial` + q + `,` + q + `entries` + q + `],type:` + q + `OBJECT` + q + `}}<tool|><turn|>` + "\n" +
		"<|turn>user\nRecord<turn|>\n<|turn>model\n"

	assert.Equal(t, expected, got)
}
