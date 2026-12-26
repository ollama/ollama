package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/template"
	"github.com/ollama/ollama/types/model"
)

func TestTrainCommand(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_HOST", "127.0.0.1:11434")
	root := NewCLI()
	train, _, err := root.Find([]string{"train"})
	if err != nil || train.Name() != "train" || !strings.Contains(train.Short, "experimental") {
		t.Fatalf("train command = %v, %v", train, err)
	}
	if taskOnly, err := train.Flags().GetBool("task-only"); err != nil || taskOnly {
		t.Fatalf("expected chat by default, task-only = %v, %v", taskOnly, err)
	}
	for _, tc := range []struct {
		args []string
		want string
	}{
		{[]string{"student"}, "describe a task"},
		{[]string{"student", "sort tickets"}, "--teacher"},
		{[]string{"student:cloud", "sort tickets"}, "output model"},
		{[]string{"student", "--from", "kimi-k3.1-pro:cloud"}, "local student"},
		{[]string{"Qwen3.5:4b", "sort tickets"}, "new model name"},
		{[]string{"qwen3.5:4b", "--from", "qwen3.5:4b:local"}, "new model name"},
		{[]string{"student", "--from", "qwen3.5:4b:cloud:local"}, "local student"},
		{[]string{"student", "--examples", "1"}, "2 examples"},
		{[]string{"student", "--epochs", "0"}, "1 epoch"},
		{[]string{"student", "--examples", "5", "--data", "f"}, "if any flags"},
	} {
		root := NewCLI()
		root.SetArgs(append([]string{"train"}, tc.args...))
		if err := root.ExecuteContext(t.Context()); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("train %q: got %v, want error containing %q", tc.args, err, tc.want)
		}
	}
}

func TestReadTrainData(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tickets.jsonl")
	for _, tc := range []struct{ data, want string }{
		{"", "at least two"},
		{"{\"prompt\":\"a\"}\ninvalid", ":2:"},
		{"{\"response\":\"b\"}", "missing prompt"},
		{"{\"prompt\":\"a\"}\n{\"prompt\":\" a \"}", "duplicate"},
	} {
		if err := os.WriteFile(path, []byte(tc.data), 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := readTrainData(path); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("data %q: got %v, want %q", tc.data, err, tc.want)
		}
	}
}

const testTeacher = "kimi-k3.1-pro:cloud"

func teacherClient(t *testing.T, reply func(api.ChatRequest) api.ChatResponse) *api.Client {
	t.Helper()
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" || r.URL.Path != "/api/chat" {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL)
		}
		var req api.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		if req.Model != testTeacher || req.Stream == nil || *req.Stream || len(req.Format) != 0 {
			t.Errorf("unexpected teacher request: %+v", req)
		}
		json.NewEncoder(w).Encode(reply(req))
	}))
	t.Cleanup(s.Close)
	u, err := url.Parse(s.URL)
	if err != nil {
		t.Fatal(err)
	}
	return api.NewClient(u, s.Client())
}

func TestTrainOnlySendUnlabeledPrompts(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tickets.jsonl")
	data := "{\"prompt\":\"private\",\"response\":\"billing\"}\n\n{\"prompt\":\"locked out\"}\n"
	if err := os.WriteFile(path, []byte(data), 0600); err != nil {
		t.Fatal(err)
	}
	rows, err := readTrainData(path)
	if err != nil {
		t.Fatal(err)
	}
	client := teacherClient(t, func(req api.ChatRequest) api.ChatResponse {
		if len(req.Messages) != 2 || req.Messages[0].Role != "system" || req.Messages[0].Content != "classify" ||
			req.Messages[1].Role != "user" || req.Messages[1].Content != "locked out" {
			t.Errorf("unexpected messages: %+v", req.Messages)
		}
		return api.ChatResponse{Done: true, Message: api.Message{Content: " access ", Thinking: "omit this"}}
	})
	opts := trainOptions{teacher: testTeacher}
	got, err := opts.teach(t.Context(), client, "classify", rows, io.Discard)
	want := []trainExample{{"private", "billing"}, {"locked out", "access"}}
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("rows = %+v, %v", got, err)
	}
}

func TestTrainTeacherGeneratesExamples(t *testing.T) {
	const valid = `[{"prompt":"one","response":"1"},{"prompt":"two","response":"2"}]`
	for _, tc := range []struct {
		name, content, reason string
		ok                    bool
	}{
		{"valid", "```json\n" + valid + "\n```", "stop", true},
		{"truncated", valid, "length", false},
		{"missing", "", "stop", false},
		{"malformed", "oops", "stop", false},
		{"short", `[{"prompt":"a","response":"b"}]`, "stop", false},
		{"empty", `[{"prompt":"a","response":"b"},{"prompt":"c","response":" "}]`, "stop", false},
		{"duplicate", `[{"prompt":"a","response":"b"},{"prompt":"a","response":"c"}]`, "stop", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := teacherClient(t, func(req api.ChatRequest) api.ChatResponse {
				if len(req.Messages) != 2 || !strings.Contains(req.Messages[1].Content, "spell numbers") ||
					!strings.Contains(req.Messages[0].Content, "standalone user input") ||
					!strings.Contains(req.Messages[0].Content, "will not see the task description") {
					t.Errorf("bad teacher instructions: %+v", req.Messages)
				}
				return api.ChatResponse{Done: true, DoneReason: tc.reason, Message: api.Message{Content: tc.content, Thinking: "discard"}}
			})
			o := trainOptions{teacher: testTeacher, examples: 2}
			got, err := o.teach(t.Context(), client, "spell numbers", nil, io.Discard)
			if (err == nil) != tc.ok || tc.ok && !slices.Equal(got, []trainExample{{"one", "1"}, {"two", "2"}}) {
				t.Fatalf("rows = %+v, err = %v", got, err)
			}
		})
	}
}

func TestSaveTrainedModel(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	layer := func(name, data, kind string) manifest.Layer {
		t.Helper()
		l, err := manifest.NewLayer(strings.NewReader(data), kind)
		if err != nil {
			t.Fatal(err)
		}
		l.Name = name
		l.Status = "" // Only persisted fields round-trip through the manifest.
		return l
	}
	kept := layer("shared.weight", "base", manifest.MediaTypeImageTensor)
	updated := layer("down.weight", "new", manifest.MediaTypeImageTensor)
	old := layer("down.weight", "old", manifest.MediaTypeImageTensor)
	base := &manifest.Manifest{Layers: []manifest.Layer{
		kept, old,
		layer("", "old instructions", manifest.MediaTypeImageSystem),
		layer("", `[{"role":"user","content":"old history"}]`, manifest.MediaTypeImageMessages),
		layer("draft.abc", "draft", manifest.MediaTypeImageTensor),
		layer("", "license", manifest.MediaTypeImageLicense),
	}}
	cfg := model.ConfigV2{Renderer: "qwen3.5", Parser: "qwen3.5", Capabilities: []string{"thinking"}, Draft: &model.Draft{}}
	var chat trainOptions
	chatName := model.ParseName("assistant")
	if err := chat.saveTrainedModel(t.Context(), chatName, base, cfg, "route tickets", updated); err != nil {
		t.Fatal(err)
	}
	saved, err := manifest.ParseNamedManifestForRunner(chatName, manifest.RunnerMLX)
	if err != nil {
		t.Fatal(err)
	}
	chatCfg, err := readConfigV2(saved)
	if err != nil {
		t.Fatal(err)
	}
	if chatCfg.Renderer != cfg.Renderer || chatCfg.Parser != cfg.Parser || chatCfg.Draft == nil ||
		!slices.Equal(chatCfg.Capabilities, cfg.Capabilities) {
		t.Fatalf("chat configuration changed: %+v", chatCfg)
	}
	wantLayers := slices.Clone(base.Layers)
	wantLayers[1] = updated
	if !slices.Equal(saved.Layers, wantLayers) {
		t.Fatal("chat should inherit every layer except the updated weight")
	}
	for _, student := range []*manifest.Manifest{base, saved} {
		prefix, err := chat.studentPrefix(student, "route tickets")
		if err != nil || len(prefix) != 2 || prefix[0].Role != "system" || prefix[0].Content != "old instructions" ||
			prefix[1].Role != "user" || prefix[1].Content != "old history" {
			t.Fatalf("unexpected chat prefix: %+v, %v", prefix, err)
		}
	}
	task := trainOptions{taskOnly: true}
	name := model.ParseName("triage")
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := task.saveTrainedModel(ctx, name, base, cfg, "route tickets", updated); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled save: %v", err)
	}
	if err := task.saveTrainedModel(t.Context(), name, base, cfg, "route tickets", updated); err != nil {
		t.Fatal(err)
	}
	m, err := manifest.ParseNamedManifestForRunner(name, manifest.RunnerMLX)
	if err != nil {
		t.Fatal(err)
	}
	out, err := readConfigV2(m)
	if err != nil {
		t.Fatal(err)
	}
	if out.Renderer != cfg.Renderer || out.Parser != "" || out.Draft != nil || !slices.Equal(out.Capabilities, []string{"completion"}) {
		t.Fatalf("bad config: %+v", out)
	}
	if weights := m.TensorLayers(); len(weights) != 2 || weights[0].Digest != kept.Digest || weights[1].Digest != updated.Digest || base.Layers[1] != old {
		t.Fatal("did not replace exactly one weight in the new model")
	}
	var system, license bool
	for _, l := range m.Layers {
		switch l.MediaType {
		case manifest.MediaTypeImageMessages:
			t.Fatal("inherited student history")
		case manifest.MediaTypeImageLicense:
			license = true
		case manifest.MediaTypeImageSystem:
			f, err := l.Open()
			if err != nil {
				t.Fatal(err)
			}
			data, err := io.ReadAll(f)
			f.Close()
			if err != nil || string(data) != "route tickets" {
				t.Fatalf("system = %q, %v", data, err)
			}
			system = true
		}
	}
	if !system || !license {
		t.Fatal("missing task or license")
	}
	if err := task.saveTrainedModel(t.Context(), name, base, cfg, "route tickets", old); err == nil {
		t.Fatal("overwrote trained model")
	}
}

func TestTrainDataRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "training.jsonl")
	want := []trainExample{{"multi\nline", "alpha"}, {"space", "two words"}}
	if err := writeTrainData(path, want); err != nil {
		t.Fatal(err)
	}
	if err := writeTrainData(path, nil); !errors.Is(err, os.ErrExist) {
		t.Fatalf("existing file: got %v, want os.ErrExist", err)
	}
	got, err := readTrainData(path)
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("read back %+v, %v", got, err)
	}
}

func TestTrainStudentPrompt(t *testing.T) {
	examples, err := renderTrainExamples("qwen3.5", []api.Message{{Role: "system", Content: "classify"}}, []trainExample{{"no access", "locked"}})
	if err != nil {
		t.Fatal(err)
	}
	const prompt = "<|im_start|>system\nclassify<|im_end|>\n<|im_start|>user\nno access<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
	if len(examples) != 1 || examples[0].Prompt != prompt || examples[0].Response != "locked" {
		t.Fatalf("student examples = %+v", examples)
	}
}

func TestTrainChatPrompt(t *testing.T) {
	var opts trainOptions
	prefix, err := opts.studentPrefix(&manifest.Manifest{}, "Return only the priority.")
	if err != nil {
		t.Fatal(err)
	}
	const request = "Classify the priority of this ticket. My saved notebook is gone."
	for _, renderer := range []string{"inkling2", "qwen3.5"} {
		examples, err := renderTrainExamples(renderer, prefix, []trainExample{{request, "P1"}})
		if err != nil {
			t.Fatal(err)
		}
		prompt := examples[0].Prompt
		if !strings.Contains(prompt, request) || strings.Contains(prompt, "Return only the priority.") {
			t.Errorf("%s received the wrong instructions: %q", renderer, prompt)
		}
	}
}

func TestTrainInklingPrompt(t *testing.T) {
	tmpl, err := template.Parse(inklingTextTemplate)
	if err != nil {
		t.Fatal(err)
	}
	for _, task := range []string{"", "Return five fields."} {
		prefix, err := (trainOptions{taskOnly: true}).studentPrefix(nil, task)
		if err != nil {
			t.Fatal(err)
		}
		examples, err := renderTrainExamples("inkling2", prefix, []trainExample{{"At noon", "0 12 * * *"}})
		if err != nil {
			t.Fatal(err)
		}
		var messages []api.Message
		if task != "" {
			messages = append(messages, api.Message{Role: "system", Content: task})
		}
		messages = append(messages, api.Message{Role: "user", Content: "At noon"})
		var served strings.Builder
		if err := tmpl.Execute(&served, template.Values{Messages: messages}); err != nil {
			t.Fatal(err)
		}
		got := served.String()
		if got != examples[0].Prompt || !strings.HasSuffix(got, "<|message_model|><|content_text|>") {
			t.Fatalf("serving prompt %q, training prompt %q", got, examples[0].Prompt)
		}
	}
}
