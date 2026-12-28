//go:build windows || darwin

package ui

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlxrunner/model/audio"
)

func TestStudioLocalTasks(t *testing.T) {
	wav := audio.EncodeWAV([]float32{0, 0.2, 0.1, 0}, 24000)
	picture := []byte("\x89PNG\r\n\x1a\nexample")
	var calls atomic.Int32
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Cookie") != "" {
			t.Error("desktop cookies leaked to engine")
		}
		if r.URL.Path == "/api/tags" {
			fmt.Fprint(w, `{"models":[
    {"name":"look:latest","digest":"v1","capabilities":["vision","completion","audio"]},
    {"name":"speak:latest","digest":"v1","capabilities":["speech"]},
    {"name":"embed:latest","digest":"v1","capabilities":["embedding","vision","audio"]},
    {"name":"decide:latest","digest":"v1","capabilities":["decision","vision"]},
    {"name":"proxy:latest","digest":"v1","remote_host":"https://ollama.com","capabilities":["speech"]},
    {"name":"gemma4:31b-cloud","digest":"v1","capabilities":["completion","vision"]}
   ]}`)
			return
		}
		calls.Add(1)
		switch r.URL.Path {
		case "/api/chat":
			var req api.ChatRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil || len(req.Messages) != 1 || req.Messages[0].Content != "read this" || len(req.Messages[0].Images) != 1 || !bytes.Equal(req.Messages[0].Images[0], picture) {
				t.Errorf("unexpected image request %+v", req)
			}
			fmt.Fprintln(w, `{"message":{"content":"Sample "}}`)
			fmt.Fprintln(w, `{"message":{"content":"text"},"done":true,"load_duration":5000000}`)
		case "/v1/audio/transcriptions", "/v1/audio/translations":
			input, info, err := r.FormFile("file")
			if err != nil {
				t.Error(err)
				return
			}
			defer input.Close()
			data, _ := io.ReadAll(input)
			if info.Filename != "input.wav" || !bytes.Equal(data, wav) || r.FormValue("model") != "look:latest" || r.FormValue("response_format") != "json" {
				t.Error("incorrect multipart request")
			}
			if r.URL.Path == "/v1/audio/translations" {
				if r.FormValue("to_language") != "fr" {
					t.Error("wrong language")
				}
				fmt.Fprint(w, `{"text":"Bonjour"}`)
			} else {
				fmt.Fprint(w, `{"text":"Hello"}`)
			}
		case "/v1/audio/speech":
			fields := map[string]string{}
			if err := json.NewDecoder(r.Body).Decode(&fields); err != nil {
				t.Error(err)
				return
			}
			if fields["voice"] == "unavailable" {
				w.WriteHeader(400)
				fmt.Fprint(w, `{"error":{"message":"Unknown voice"}}`)
				return
			}
			if fields["voice"] != "Sage" || fields["input"] != "Hi" || fields["response_format"] != "wav" {
				t.Error(fields)
			}
			w.Header().Set("Content-Type", "audio/wav")
			w.Write(wav)
		case "/api/embed":
			var payload struct {
				Input []map[string]string `json:"input"`
			}
			if err := json.NewDecoder(r.Body).Decode(&payload); err != nil || len(payload.Input) != 2 || payload.Input[0]["image"] == "" || payload.Input[1]["audio"] == "" || payload.Input[0]["text"] != "first" {
				t.Errorf("bad multimodal request %+v", payload)
			}
			fmt.Fprint(w, `{"embeddings":[[0,1],[1,0]]}`)
		case "/v1/systemone":
			var task api.SystemOneRequest
			if err := json.NewDecoder(r.Body).Decode(&task); err != nil {
				t.Error(err)
				return
			}
			q, _ := task.Questions.Get("answer")
			if string(q.Instructions) != `"Is it valid?"` || string(task.State) != `"document"` || len(task.Images) != 1 {
				t.Errorf("%+v", task)
			}
			if q.Type == "choice" {
				if string(q.Criteria) != `{"maybe":null,"yes":null}` {
					t.Error(string(q.Criteria))
				}
				fmt.Fprint(w, `{"answers":{"answer":{"type":"choice","choice":"yes","probabilities":{"yes":0.76,"maybe":0.24}}}}`)
			} else {
				fmt.Fprint(w, `{"answers":{"answer":{"type":"noul","noul":0.83}}}`)
			}
		default:
			t.Errorf("unexpected engine path %s", r.URL.Path)
		}
	}))
	defer engine.Close()
	t.Setenv("OLLAMA_HOST", engine.URL)
	h := (&Server{Token: "studio"}).Handler()
	run := func(req studioRequest, status int) string {
		t.Helper()
		body, err := json.Marshal(req)
		if err != nil {
			t.Fatal(err)
		}
		r := httptest.NewRequest("POST", "/api/v1/studio", bytes.NewBuffer(body))
		r.AddCookie(&http.Cookie{Name: "token", Value: "studio"})
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != status {
			t.Fatalf("%s got %d: %s", req.Task, w.Code, w.Body)
		}
		if status == 200 && w.Header().Get("Cache-Control") != "no-store" {
			t.Error("studio response can be cached")
		}
		return w.Body.String()
	}
	request := func(model, task, text string, data []byte) studioRequest {
		return studioRequest{installedAction: installedAction{Model: model, Digest: "v1"}, Task: task, Inputs: []studioInput{{Text: text, Data: data}}}
	}
	if out := run(request("look", "vision", "read this", picture), 200); !strings.Contains(out, "Sample text") || !strings.Contains(out, "5000000") {
		t.Error(out)
	}
	transcript := request("look", "audio", "", wav)
	if out := run(transcript, 200); !strings.Contains(out, "Hello") {
		t.Error(out)
	}
	transcript.Language = "fr"
	if out := run(transcript, 200); !strings.Contains(out, "Bonjour") {
		t.Error(out)
	}
	voice := request("speak", "speech", "Hi", nil)
	voice.Voice = "Sage"
	if out := run(voice, 200); out != string(wav) {
		t.Error("invalid audio bytes")
	}
	voice.Voice = "unavailable"
	if out := run(voice, 502); !strings.Contains(out, "Unknown voice") {
		t.Error(out)
	}
	embed := request("embed", "compare", "first", picture)
	embed.Inputs = append(embed.Inputs, studioInput{Data: wav})
	if out := run(embed, 200); !strings.Contains(out, "[[0,1],[1,0]]") {
		t.Error(out)
	}
	question := request("decide", "decision", "document", picture)
	question.Question = "Is it valid?"
	if out := run(question, 200); !strings.Contains(out, "0.83") {
		t.Error(out)
	}
	question.Labels = []string{"maybe", "yes"}
	if out := run(question, 200); !strings.Contains(out, "0.76") {
		t.Error(out)
	}
	count := calls.Load()
	question.Labels = []string{"same", "same"}
	run(question, 400)
	run(request("missing", "speech", "hi", nil), 409)
	run(request("gemma4:31b-cloud", "vision", "read this", picture), 403)
	run(request("proxy", "speech", "Hi", nil), 403)
	run(request("speak", "speech", strings.Repeat("x", 4097), nil), 400)
	run(request("look", "audio", "", []byte("not-a-wav")), 400)
	run(request("look", "unsupported", "prompt", nil), 400)
	run(request("speak", "vision", "no", picture), 400)
	run(request("embed", "audio", "", wav), 400)
	run(request("embed", "vision", "no", picture), 400)
	t.Setenv("OLLAMA_HOST", "http://192.0.2.1:11434")
	run(transcript, 403)
	if calls.Load() != count {
		t.Fatal("invalid task reached inference")
	}
}
