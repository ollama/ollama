package renderers

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strings"
	"testing"
)

const (
	molmo3SourceRevision = "bf3b580d0f694d3851553f3974f54bbe349ce2f8"
	molmo3TemplateSHA256 = "ca8881757179c6d72ee512b5fc445279320cdde6189e53b4952a52344e4430a2"
	molmo3TemplatePath   = "testdata/molmo3_chat_template.jinja"
)

type molmo3ReferenceResult struct {
	Prompt         string `json:"prompt"`
	TokenIDs       []int  `json:"token_ids"`
	ProcessorError string `json:"processor_error"`
	JinjaError     string `json:"jinja_error"`
}

func TestMolmo3RendererMatchesPublisher(t *testing.T) {
	if os.Getenv("VERIFY_JINJA2") == "" {
		t.Skip("set VERIFY_JINJA2=1 with MOLMO3_REFERENCE_PYTHON, MOLMO3_REFERENCE_SOURCE, and MOLMO3_TEST_TOKENIZER for live publisher parity")
	}
	python := os.Getenv("MOLMO3_REFERENCE_PYTHON")
	source := os.Getenv("MOLMO3_REFERENCE_SOURCE")
	tokenizer := os.Getenv("MOLMO3_TEST_TOKENIZER")
	if python == "" || source == "" || tokenizer == "" {
		t.Fatal("live Molmo 3 parity requires MOLMO3_REFERENCE_PYTHON, MOLMO3_REFERENCE_SOURCE, and MOLMO3_TEST_TOKENIZER")
	}
	revision, err := exec.Command("git", "-C", source, "rev-parse", "HEAD").Output()
	if err != nil {
		t.Fatalf("resolve publisher source revision: %v", err)
	}
	if got := strings.TrimSpace(string(revision)); got != molmo3SourceRevision {
		t.Fatalf("publisher source revision = %s, want %s", got, molmo3SourceRevision)
	}
	template, err := os.ReadFile(molmo3TemplatePath)
	if err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprintf("%x", sha256.Sum256(template)); got != molmo3TemplateSHA256 {
		t.Fatalf("publisher template SHA256 = %s, want %s", got, molmo3TemplateSHA256)
	}

	for _, tc := range molmo3TestCases() {
		t.Run(tc.name, func(t *testing.T) {
			reference := renderMolmo3Reference(t, python, source, tokenizer, tc)
			if tc.referenceError != "" {
				if !strings.Contains(reference.ProcessorError, tc.referenceError) {
					t.Fatalf("publisher processor error = %q, want error containing %q", reference.ProcessorError, tc.referenceError)
				}
				if reference.JinjaError == "" {
					t.Fatal("publisher Jinja template unexpectedly accepted invalid roles")
				}
			} else {
				if reference.ProcessorError != "" || reference.JinjaError != "" {
					t.Fatalf("publisher rendering failed: processor=%q jinja=%q", reference.ProcessorError, reference.JinjaError)
				}
				if reference.Prompt != tc.want {
					t.Fatalf("publisher prompt mismatch\n got: %q\nwant: %q", reference.Prompt, tc.want)
				}
				if !slices.Equal(reference.TokenIDs, tc.wantTokenIDs) {
					t.Fatalf("publisher token IDs mismatch\n got: %v\nwant: %v", reference.TokenIDs, tc.wantTokenIDs)
				}
			}

			got, err := (&Molmo3Renderer{}).Render(tc.messages, tc.tools, nil)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("Render error = %v, want error containing %q", err, tc.wantErr)
				}
				if got != "" {
					t.Fatalf("Render prompt = %q on error, want empty", got)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if tc.referenceError != "" {
				// User-fragment coalescing is a serving policy, not reference behavior.
				if got != tc.want {
					t.Fatalf("normalized prompt = %q, want %q", got, tc.want)
				}
				return
			}
			if got != reference.Prompt {
				t.Fatalf("renderer differs from publisher\n got: %q\nwant: %q", got, reference.Prompt)
			}
		})
	}
}

func renderMolmo3Reference(t *testing.T, python, source, tokenizer string, tc molmo3TestCase) molmo3ReferenceResult {
	t.Helper()
	// The renderer ignores system messages; the reference template does not.
	messages := make([]map[string]any, 0, len(tc.messages))
	for _, message := range tc.messages {
		if message.Role == "system" {
			continue
		}
		item := map[string]any{"role": message.Role, "content": message.Content}
		content := message.Content
		var parts []map[string]any
		if strings.Contains(content, "<|video|>") {
			parts = append(parts, map[string]any{"type": "video"})
			content = strings.ReplaceAll(content, "<|video|>", "")
		}
		for range message.Images {
			parts = append(parts, map[string]any{"type": "image"})
		}
		if len(parts) > 0 {
			if content != "" {
				parts = append(parts, map[string]any{"type": "text", "text": content})
			}
			item["content"] = parts
		}
		if len(message.ToolCalls) > 0 {
			item["tool_calls"] = message.ToolCalls
		}
		messages = append(messages, item)
	}
	input, err := json.Marshal(map[string]any{
		"messages":              messages,
		"tools":                 tc.tools,
		"add_generation_prompt": len(messages) == 0 || messages[len(messages)-1]["role"] != "assistant",
	})
	if err != nil {
		t.Fatal(err)
	}

	const script = `
import hashlib
import json
import sys
from pathlib import Path

source, template_path, tokenizer_path = sys.argv[1:4]
sys.path.insert(0, source)
from transformers import AutoTokenizer
from transformers.utils.chat_template_utils import render_jinja_template
from molmo3_hf import Molmo3Processor

case = json.load(sys.stdin)
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
processor = Molmo3Processor.from_pretrained(tokenizer_path, local_files_only=True)
template = Path(template_path).read_text()
result = {}
try:
    processor_prompt = processor._format_chat(case["messages"], case["add_generation_prompt"])
except Exception as exc:
    result["processor_error"] = str(exc)
try:
    rendered, _ = render_jinja_template(
        [case["messages"]], tools=case.get("tools"), chat_template=template,
        add_generation_prompt=case["add_generation_prompt"])
    jinja_prompt = rendered[0]
except Exception as exc:
    result["jinja_error"] = str(exc)
if "processor_error" not in result and "jinja_error" not in result:
    if processor_prompt != jinja_prompt:
        raise AssertionError((processor_prompt, jinja_prompt))
    result["prompt"] = processor_prompt
    result["token_ids"] = tokenizer.encode(processor_prompt, add_special_tokens=False)
elif "processor_error" not in result or "jinja_error" not in result:
    raise AssertionError("processor and Jinja disagreement: " + repr(result))
json.dump(result, sys.stdout, ensure_ascii=False)
`
	cmd := exec.Command(python, "-c", script, source, molmo3TemplatePath, tokenizer)
	cmd.Stdin = bytes.NewReader(input)
	cmd.Env = slices.DeleteFunc(os.Environ(), func(entry string) bool {
		return strings.HasPrefix(entry, "PYTHONPATH=") || strings.HasPrefix(entry, "PYTHONHOME=")
	})
	cmd.Env = append(cmd.Env, "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	output, err := cmd.Output()
	if err != nil {
		t.Fatalf("execute live publisher reference: %v\n%s", err, stderr.String())
	}
	var result molmo3ReferenceResult
	if err := json.Unmarshal(output, &result); err != nil {
		t.Fatalf("decode publisher reference output %q: %v", output, err)
	}
	return result
}
