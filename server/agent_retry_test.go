package server

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

func TestAgentRetriesMalformedToolCall(t *testing.T) {
	gin.SetMode(gin.TestMode)

	const thinking = "<|channel>thought\nI should edit the file.<channel|>"
	for _, tt := range []struct {
		name, parser, thinking, reply, message string
		failures                               int
		wantErr                                bool
	}{
		{"missing brace", "gemma4", thinking, "<|tool_call>call:edit<tool_call|>", "expected '{' in tool call", 1, false},
		{"missing prefix", "gemma4", thinking, "<|tool_call>edit{}<tool_call|>", "expected 'call:' prefix", 1, false},
		{"bad arguments", "gemma4", thinking, "<|tool_call>call:edit{path:}<tool_call|>", `invalid arguments in call to tool "edit"`, 2, false},
		{"gives up", "gemma4", thinking, "<|tool_call>call:edit{path:}<tool_call|>", `invalid arguments in call to tool "edit"`, 3, true},
		{"before any output", "qwen3", "", "<tool_call>{bad</tool_call>", "failed to parse JSON", 1, false},
		{"unrelated error", "gemma4", thinking, "", "runner stopped", 1, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var requests int
			mock := mockRunner{
				CompletionFn: func(_ context.Context, _ llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
					requests++
					if tt.thinking != "" {
						fn(llm.CompletionResponse{Content: tt.thinking})
					}
					if requests <= tt.failures {
						if tt.reply == "" {
							return errors.New(tt.message)
						}
						fn(llm.CompletionResponse{Content: tt.reply})
						return nil
					}
					fn(llm.CompletionResponse{Content: "done", Done: true, DoneReason: llm.DoneReasonStop})
					return nil
				},
			}
			s := newServerWithMockRunner(t, &mock)
			createParserModel(t, s, "test", tt.parser)

			router := gin.New()
			router.POST("/api/chat", s.ChatHandler)
			backend := httptest.NewServer(router)
			defer backend.Close()
			base, err := url.Parse(backend.URL)
			if err != nil {
				t.Fatal(err)
			}

			var think *api.ThinkValue
			if tt.thinking != "" {
				think = &api.ThinkValue{Value: true}
			}
			session := &agent.Session{Client: api.NewClient(base, http.DefaultClient)}
			result, err := session.Run(t.Context(), agent.RunOptions{
				Model:       "test",
				NewMessages: []api.Message{{Role: "user", Content: "hi"}},
				Think:       think,
			})
			if tt.wantErr {
				if err == nil || !strings.Contains(err.Error(), tt.message) || requests != tt.failures {
					t.Fatalf("got error %v after %d requests, want %q after %d", err, requests, tt.message, tt.failures)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if len(result.Messages) != tt.failures+2 {
				t.Fatalf("got %d messages, want prompt, %d corrections and answer", len(result.Messages), tt.failures)
			}
			for _, msg := range result.Messages[1 : tt.failures+1] {
				if msg.Role != "user" || !strings.Contains(msg.Content, tt.message) {
					t.Errorf("got correction %+v, want %q", msg, tt.message)
				}
			}
		})
	}
}
