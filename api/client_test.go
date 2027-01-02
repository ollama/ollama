package api

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"testing"
)

func TestClientFromEnvironment(t *testing.T) {
	type testCase struct {
		value  string
		expect string
		err    error
	}

	testCases := map[string]*testCase{
		"empty":                      {value: "", expect: "http://127.0.0.1:11434"},
		"only address":               {value: "1.2.3.4", expect: "http://1.2.3.4:11434"},
		"only port":                  {value: ":1234", expect: "http://:1234"},
		"address and port":           {value: "1.2.3.4:1234", expect: "http://1.2.3.4:1234"},
		"scheme http and address":    {value: "http://1.2.3.4", expect: "http://1.2.3.4:80"},
		"scheme https and address":   {value: "https://1.2.3.4", expect: "https://1.2.3.4:443"},
		"scheme, address, and port":  {value: "https://1.2.3.4:1234", expect: "https://1.2.3.4:1234"},
		"hostname":                   {value: "example.com", expect: "http://example.com:11434"},
		"hostname and port":          {value: "example.com:1234", expect: "http://example.com:1234"},
		"scheme http and hostname":   {value: "http://example.com", expect: "http://example.com:80"},
		"scheme https and hostname":  {value: "https://example.com", expect: "https://example.com:443"},
		"scheme, hostname, and port": {value: "https://example.com:1234", expect: "https://example.com:1234"},
		"trailing slash":             {value: "example.com/", expect: "http://example.com:11434"},
		"trailing slash port":        {value: "example.com:1234/", expect: "http://example.com:1234"},
	}

	for k, v := range testCases {
		t.Run(k, func(t *testing.T) {
			t.Setenv("OLLAMA_HOST", v.value)

			client, err := ClientFromEnvironment()
			if err != v.err {
				t.Fatalf("expected %s, got %s", v.err, err)
			}

			if client.base.String() != v.expect {
				t.Fatalf("expected %s, got %s", v.expect, client.base.String())
			}
		})
	}
}

// testError represents an internal error type with status code and message
// this is used since the error response from the server is not a standard error struct
type testError struct {
	message    string
	statusCode int
	raw        bool // if true, write message as-is instead of JSON encoding
}

func (e testError) Error() string {
	return e.message
}

func TestClientStream(t *testing.T) {
	testCases := []struct {
		name      string
		responses []any
		wantErr   string
	}{
		{
			name: "immediate error response",
			responses: []any{
				testError{
					message:    "test error message",
					statusCode: http.StatusBadRequest,
				},
			},
			wantErr: "test error message",
		},
		{
			name: "error after successful chunks, ok response",
			responses: []any{
				ChatResponse{Message: Message{Content: "partial response 1"}},
				ChatResponse{Message: Message{Content: "partial response 2"}},
				testError{
					message:    "mid-stream error",
					statusCode: http.StatusOK,
				},
			},
			wantErr: "mid-stream error",
		},
		{
			name: "http status error takes precedence over general error",
			responses: []any{
				testError{
					message:    "custom error message",
					statusCode: http.StatusInternalServerError,
				},
			},
			wantErr: "500",
		},
		{
			name: "successful stream completion",
			responses: []any{
				ChatResponse{Message: Message{Content: "chunk 1"}},
				ChatResponse{Message: Message{Content: "chunk 2"}},
				ChatResponse{
					Message:    Message{Content: "final chunk"},
					Done:       true,
					DoneReason: "stop",
				},
			},
		},
		{
			name: "plain text error response",
			responses: []any{
				"internal server error",
			},
			wantErr: "internal server error",
		},
		{
			name: "HTML error page",
			responses: []any{
				"<html><body>404 Not Found</body></html>",
			},
			wantErr: "404 Not Found",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				flusher, ok := w.(http.Flusher)
				if !ok {
					t.Fatal("expected http.Flusher")
				}

				w.Header().Set("Content-Type", "application/x-ndjson")

				for _, resp := range tc.responses {
					if errResp, ok := resp.(testError); ok {
						w.WriteHeader(errResp.statusCode)
						err := json.NewEncoder(w).Encode(map[string]string{
							"error": errResp.message,
						})
						if err != nil {
							t.Fatal("failed to encode error response:", err)
						}
						return
					}

					if str, ok := resp.(string); ok {
						fmt.Fprintln(w, str)
						flusher.Flush()
						continue
					}

					if err := json.NewEncoder(w).Encode(resp); err != nil {
						t.Fatalf("failed to encode response: %v", err)
					}
					flusher.Flush()
				}
			}))
			defer ts.Close()

			client := NewClient(&url.URL{Scheme: "http", Host: ts.Listener.Addr().String()}, http.DefaultClient)

			var receivedChunks []ChatResponse
			err := client.stream(t.Context(), http.MethodPost, "/v1/chat", nil, func(chunk []byte) error {
				var resp ChatResponse
				if err := json.Unmarshal(chunk, &resp); err != nil {
					return fmt.Errorf("failed to unmarshal chunk: %w", err)
				}
				receivedChunks = append(receivedChunks, resp)
				return nil
			})

			if tc.wantErr != "" {
				if err == nil {
					t.Fatal("expected error but got nil")
				}
				if !strings.Contains(err.Error(), tc.wantErr) {
					t.Errorf("expected error containing %q, got %v", tc.wantErr, err)
				}
				return
			}
			if err != nil {
				t.Errorf("unexpected error: %v", err)
			}
		})
	}
}

func TestClientStreamReportsReadErrors(t *testing.T) {
	const chunk = `{"message":{"content":"partial"}}` + "\n"
	const fragment = `{"message":{"content":"cut off`
	const final = `{"done":true,"message":{"content":"final"}}`
	for _, tc := range []struct {
		name             string
		body             string
		readErr          error
		cancelAfterChunk bool
		wantChunks       []string
		wantDone         bool
		wantErr          error
		wantMessage      string
	}{
		{name: "cut-off record", body: chunk + fragment, readErr: io.ErrUnexpectedEOF, wantChunks: []string{"partial"}, wantErr: io.ErrUnexpectedEOF},
		{name: "cut-off record after cancellation", body: chunk + fragment, readErr: io.ErrUnexpectedEOF, cancelAfterChunk: true, wantChunks: []string{"partial"}, wantErr: io.ErrUnexpectedEOF},
		{name: "complete malformed line", body: chunk + fragment + "\n", readErr: io.ErrUnexpectedEOF, wantChunks: []string{"partial"}, wantMessage: fragment},
		{name: "valid final record without newline", body: chunk + final, readErr: io.EOF, wantChunks: []string{"partial", "final"}, wantDone: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := NewClient(
				&url.URL{Scheme: "http", Host: "example.com"},
				&http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
					return &http.Response{
						StatusCode: http.StatusOK,
						Body:       io.NopCloser(&failingReader{data: []byte(tc.body), err: tc.readErr}),
					}, nil
				})},
			)
			var chunks []string
			var done bool
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			err := client.Chat(ctx, &ChatRequest{}, func(resp ChatResponse) error {
				chunks = append(chunks, resp.Message.Content)
				done = done || resp.Done
				if tc.cancelAfterChunk {
					cancel()
				}
				return nil
			})
			if !slices.Equal(chunks, tc.wantChunks) || done != tc.wantDone {
				t.Errorf("got chunks %q, done %t; want chunks %q, done %t", chunks, done, tc.wantChunks, tc.wantDone)
			}
			if tc.wantMessage != "" {
				if err == nil || err.Error() != tc.wantMessage {
					t.Fatalf("got error %v, want %q", err, tc.wantMessage)
				}
			} else if !errors.Is(err, tc.wantErr) {
				t.Fatalf("got error %v, want %v", err, tc.wantErr)
			}
		})
	}
}

func TestClientGenerationStreamRequiresDone(t *testing.T) {
	stopStreaming := false
	callbackErr := errors.New("callback stopped")
	for _, endpoint := range []string{"chat", "generate"} {
		t.Run(endpoint, func(t *testing.T) {
			partial := `{"done":false,"response":"partial"}` + "\n"
			if endpoint == "chat" {
				partial = `{"done":false,"message":{"role":"assistant","content":"partial"}}` + "\n"
			}
			for _, tc := range []struct {
				name        string
				statusCode  int
				body        string
				stream      *bool
				debug       bool
				cancel      bool
				callbackErr error
				wantDone    []bool
				wantText    string
				wantErr     error
				wantMessage string
			}{
				{name: "empty stream", wantErr: io.ErrUnexpectedEOF},
				{
					name:       "empty 401 response",
					statusCode: http.StatusUnauthorized,
					wantErr:    AuthorizationError{StatusCode: http.StatusUnauthorized, Status: "401 Unauthorized"},
				},
				{
					name:       "empty 503 response",
					statusCode: http.StatusServiceUnavailable,
					wantErr:    StatusError{StatusCode: http.StatusServiceUnavailable, Status: "503 Service Unavailable"},
				},
				{name: "partial stream", body: partial, wantDone: []bool{false}, wantText: "partial", wantErr: io.ErrUnexpectedEOF},
				{name: "truncated JSON", body: partial + `{"done":tr`, wantDone: []bool{false}, wantText: "partial", wantErr: io.ErrUnexpectedEOF},
				{name: "malformed final JSON", body: partial + `{"done":}`, wantDone: []bool{false}, wantText: "partial", wantMessage: `{"done":}`},
				{name: "malformed newline-terminated JSON", body: partial + `{"done":tr` + "\n", wantDone: []bool{false}, wantText: "partial", wantMessage: `{"done":tr`},
				{name: "complete stream", body: "{\"done\":false}\n{\"done\":true}\n", wantDone: []bool{false, true}},
				{name: "complete final JSON without newline", body: partial + `{"done":true}`, wantDone: []bool{false, true}, wantText: "partial"},
				{name: "server error", body: "{\"done\":false}\n{\"error\":\"runner failed\"}\n", wantDone: []bool{false}, wantMessage: "runner failed"},
				{name: "callback error", body: "{\"done\":false}\n", callbackErr: callbackErr, wantDone: []bool{false}, wantErr: callbackErr},
				{name: "canceled", body: "{\"done\":false}\n", cancel: true, wantDone: []bool{false}, wantErr: context.Canceled},
				{name: "non-streaming", body: "{\"done\":false}", stream: &stopStreaming, wantDone: []bool{false}},
				{name: "debug render only", body: "{\"debug_info\":{\"rendered_template\":\"test\"}}", debug: true, wantDone: []bool{false}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					statusCode := tc.statusCode
					if statusCode == 0 {
						statusCode = http.StatusOK
					}
					client := NewClient(
						&url.URL{Scheme: "http", Host: "example.com"},
						&http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
							return &http.Response{
								StatusCode: statusCode,
								Status:     fmt.Sprintf("%d %s", statusCode, http.StatusText(statusCode)),
								Body:       io.NopCloser(strings.NewReader(tc.body)),
							}, nil
						})},
					)
					ctx, cancel := context.WithCancel(t.Context())
					defer cancel()
					var gotDone []bool
					var gotText string
					callback := func(done bool, text string) error {
						gotDone = append(gotDone, done)
						gotText += text
						if tc.cancel {
							cancel()
						}
						return tc.callbackErr
					}
					var err error
					if endpoint == "chat" {
						err = client.Chat(ctx, &ChatRequest{Stream: tc.stream, DebugRenderOnly: tc.debug}, func(resp ChatResponse) error {
							return callback(resp.Done, resp.Message.Content)
						})
					} else {
						err = client.Generate(ctx, &GenerateRequest{Stream: tc.stream, DebugRenderOnly: tc.debug}, func(resp GenerateResponse) error {
							return callback(resp.Done, resp.Response)
						})
					}
					if !slices.Equal(gotDone, tc.wantDone) || gotText != tc.wantText {
						t.Errorf("received text %q and done values %v, want %q and %v", gotText, gotDone, tc.wantText, tc.wantDone)
					}
					if tc.wantMessage != "" {
						if err == nil || err.Error() != tc.wantMessage {
							t.Fatalf("error = %v, want %q", err, tc.wantMessage)
						}
					} else if !errors.Is(err, tc.wantErr) {
						t.Fatalf("error = %v, want %v", err, tc.wantErr)
					}
				})
			}
		})
	}
}

func TestClientProgressStreamRequiresSuccess(t *testing.T) {
	stopStreaming := false
	callbackErr := errors.New("callback stopped")
	for _, endpoint := range []string{"pull", "push", "create"} {
		t.Run(endpoint, func(t *testing.T) {
			partial := `{"status":"pulling manifest"}` + "\n"
			for _, tc := range []struct {
				name         string
				statusCode   int
				body         string
				stream       *bool
				cancel       bool
				callbackErr  error
				wantStatuses []string
				wantErr      error
				wantMessage  string
			}{
				{name: "empty stream", wantErr: io.ErrUnexpectedEOF},
				{
					name:       "empty 401 response",
					statusCode: http.StatusUnauthorized,
					wantErr:    AuthorizationError{StatusCode: http.StatusUnauthorized, Status: "401 Unauthorized"},
				},
				{
					name:       "empty 503 response",
					statusCode: http.StatusServiceUnavailable,
					wantErr:    StatusError{StatusCode: http.StatusServiceUnavailable, Status: "503 Service Unavailable"},
				},
				{name: "partial stream", body: partial, wantStatuses: []string{"pulling manifest"}, wantErr: io.ErrUnexpectedEOF},
				{name: "truncated JSON", body: partial + `{"status":"suc`, wantStatuses: []string{"pulling manifest"}, wantErr: io.ErrUnexpectedEOF},
				{name: "malformed final JSON", body: partial + `{"status":}`, wantStatuses: []string{"pulling manifest"}, wantMessage: `{"status":}`},
				{name: "complete stream", body: "{\"status\":\"pulling manifest\"}\n{\"status\":\"success\"}\n", wantStatuses: []string{"pulling manifest", "success"}},
				{name: "complete final JSON without newline", body: partial + `{"status":"success"}`, wantStatuses: []string{"pulling manifest", "success"}},
				{name: "server error", body: "{\"status\":\"pulling manifest\"}\n{\"error\":\"registry failed\"}\n", wantStatuses: []string{"pulling manifest"}, wantMessage: "registry failed"},
				{name: "callback error", body: partial, callbackErr: callbackErr, wantStatuses: []string{"pulling manifest"}, wantErr: callbackErr},
				{name: "canceled", body: partial, cancel: true, wantStatuses: []string{"pulling manifest"}, wantErr: context.Canceled},
				{name: "non-streaming", body: `{"status":"pulling manifest"}`, stream: &stopStreaming, wantStatuses: []string{"pulling manifest"}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					statusCode := tc.statusCode
					if statusCode == 0 {
						statusCode = http.StatusOK
					}
					client := NewClient(
						&url.URL{Scheme: "http", Host: "example.com"},
						&http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
							return &http.Response{
								StatusCode: statusCode,
								Status:     fmt.Sprintf("%d %s", statusCode, http.StatusText(statusCode)),
								Body:       io.NopCloser(strings.NewReader(tc.body)),
							}, nil
						})},
					)
					ctx, cancel := context.WithCancel(t.Context())
					defer cancel()
					var gotStatuses []string
					callback := func(resp ProgressResponse) error {
						gotStatuses = append(gotStatuses, resp.Status)
						if tc.cancel {
							cancel()
						}
						return tc.callbackErr
					}
					var err error
					switch endpoint {
					case "pull":
						err = client.Pull(ctx, &PullRequest{Stream: tc.stream}, callback)
					case "push":
						err = client.Push(ctx, &PushRequest{Stream: tc.stream}, callback)
					case "create":
						err = client.Create(ctx, &CreateRequest{Stream: tc.stream}, callback)
					}
					if !slices.Equal(gotStatuses, tc.wantStatuses) {
						t.Errorf("received statuses %v, want %v", gotStatuses, tc.wantStatuses)
					}
					if tc.wantMessage != "" {
						if err == nil || err.Error() != tc.wantMessage {
							t.Fatalf("error = %v, want %q", err, tc.wantMessage)
						}
					} else if !errors.Is(err, tc.wantErr) {
						t.Fatalf("error = %v, want %v", err, tc.wantErr)
					}
				})
			}
		})
	}
}

func TestClientDo(t *testing.T) {
	testCases := []struct {
		name           string
		response       any
		wantErr        string
		wantStatusCode int
	}{
		{
			name: "immediate error response",
			response: testError{
				message:    "test error message",
				statusCode: http.StatusBadRequest,
			},
			wantErr:        "test error message",
			wantStatusCode: http.StatusBadRequest,
		},
		{
			name: "server error response",
			response: testError{
				message:    "internal error",
				statusCode: http.StatusInternalServerError,
			},
			wantErr:        "internal error",
			wantStatusCode: http.StatusInternalServerError,
		},
		{
			name: "successful response",
			response: struct {
				ID      string `json:"id"`
				Success bool   `json:"success"`
			}{
				ID:      "msg_123",
				Success: true,
			},
		},
		{
			name: "plain text error response",
			response: testError{
				message:    "internal server error",
				statusCode: http.StatusInternalServerError,
				raw:        true,
			},
			wantErr:        "internal server error",
			wantStatusCode: http.StatusInternalServerError,
		},
		{
			name: "HTML error page",
			response: testError{
				message:    "<html><body>404 Not Found</body></html>",
				statusCode: http.StatusNotFound,
				raw:        true,
			},
			wantErr:        "<html><body>404 Not Found</body></html>",
			wantStatusCode: http.StatusNotFound,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if errResp, ok := tc.response.(testError); ok {
					w.WriteHeader(errResp.statusCode)
					if !errResp.raw {
						err := json.NewEncoder(w).Encode(map[string]string{
							"error": errResp.message,
						})
						if err != nil {
							t.Fatal("failed to encode error response:", err)
						}
					} else {
						// Write raw message (simulates non-JSON error responses)
						fmt.Fprint(w, errResp.message)
					}
					return
				}

				w.Header().Set("Content-Type", "application/json")
				if err := json.NewEncoder(w).Encode(tc.response); err != nil {
					t.Fatalf("failed to encode response: %v", err)
				}
			}))
			defer ts.Close()

			client := NewClient(&url.URL{Scheme: "http", Host: ts.Listener.Addr().String()}, http.DefaultClient)

			var resp struct {
				ID      string `json:"id"`
				Success bool   `json:"success"`
			}
			err := client.do(t.Context(), http.MethodPost, "/v1/messages", nil, &resp)

			if tc.wantErr != "" {
				if err == nil {
					t.Fatalf("got nil, want error %q", tc.wantErr)
				}
				if err.Error() != tc.wantErr {
					t.Errorf("error message mismatch: got %q, want %q", err.Error(), tc.wantErr)
				}
				if tc.wantStatusCode != 0 {
					if statusErr, ok := err.(StatusError); ok {
						if statusErr.StatusCode != tc.wantStatusCode {
							t.Errorf("status code mismatch: got %d, want %d", statusErr.StatusCode, tc.wantStatusCode)
						}
					} else {
						t.Errorf("expected StatusError, got %T", err)
					}
				}
				return
			}

			if err != nil {
				t.Fatalf("got error %q, want nil", err)
			}

			if expectedResp, ok := tc.response.(struct {
				ID      string `json:"id"`
				Success bool   `json:"success"`
			}); ok {
				if resp.ID != expectedResp.ID {
					t.Errorf("response ID mismatch: got %q, want %q", resp.ID, expectedResp.ID)
				}
				if resp.Success != expectedResp.Success {
					t.Errorf("response Success mismatch: got %v, want %v", resp.Success, expectedResp.Success)
				}
			}
		})
	}
}

func TestHeadBlob(t *testing.T) {
	testCases := []struct {
		name       string
		statusCode int
		body       string
		wantExists bool
		wantErr    string
	}{
		{
			name:       "exists",
			statusCode: http.StatusOK,
			wantExists: true,
		},
		{
			name:       "missing",
			statusCode: http.StatusNotFound,
			body:       `{"error":"missing"}`,
		},
		{
			name:       "server error",
			statusCode: http.StatusInternalServerError,
			body:       `{"error":"stat failed"}`,
			wantErr:    "stat failed",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			client := NewClient(
				&url.URL{Scheme: "http", Host: "example.com"},
				&http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
					if req.Method != http.MethodHead {
						t.Fatalf("method = %q, want HEAD", req.Method)
					}
					if req.URL.Path != "/api/blobs/sha256:abc" {
						t.Fatalf("path = %q, want /api/blobs/sha256:abc", req.URL.Path)
					}

					status := http.StatusText(tc.statusCode)
					return &http.Response{
						StatusCode: tc.statusCode,
						Status:     fmt.Sprintf("%d %s", tc.statusCode, status),
						Body:       io.NopCloser(strings.NewReader(tc.body)),
						Header:     make(http.Header),
						Request:    req,
					}, nil
				})},
			)

			exists, err := client.HeadBlob(t.Context(), "sha256:abc")
			if tc.wantErr != "" {
				if err == nil {
					t.Fatalf("got nil, want error %q", tc.wantErr)
				}
				if err.Error() != tc.wantErr {
					t.Fatalf("error = %q, want %q", err.Error(), tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("HeadBlob() error = %v", err)
			}
			if exists != tc.wantExists {
				t.Fatalf("HeadBlob() exists = %v, want %v", exists, tc.wantExists)
			}
		})
	}
}

func TestClientWebSearchExperimentalUsesLocalRoute(t *testing.T) {
	var gotPath string
	var gotMethod string
	var gotRequest WebSearchRequest
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		gotMethod = r.Method
		if err := json.NewDecoder(r.Body).Decode(&gotRequest); err != nil {
			t.Fatal(err)
		}
		if err := json.NewEncoder(w).Encode(WebSearchResponse{
			Results: []WebSearchResult{{Title: "Ollama", URL: "https://ollama.com", Content: "models"}},
		}); err != nil {
			t.Fatal(err)
		}
	}))
	defer ts.Close()

	client := NewClient(&url.URL{Scheme: "http", Host: ts.Listener.Addr().String()}, http.DefaultClient)
	resp, err := client.WebSearchExperimental(t.Context(), &WebSearchRequest{Query: "ollama", MaxResults: 3})
	if err != nil {
		t.Fatal(err)
	}
	if gotMethod != http.MethodPost {
		t.Fatalf("method = %q, want POST", gotMethod)
	}
	if gotPath != "/api/experimental/web_search" {
		t.Fatalf("path = %q, want /api/experimental/web_search", gotPath)
	}
	if gotRequest.Query != "ollama" || gotRequest.MaxResults != 3 {
		t.Fatalf("request = %#v", gotRequest)
	}
	if len(resp.Results) != 1 || resp.Results[0].Title != "Ollama" {
		t.Fatalf("response = %#v", resp)
	}
}

func TestClientWebSearchExperimentalErrors(t *testing.T) {
	tests := []struct {
		name        string
		status      int
		body        string
		assertError func(*testing.T, error)
	}{
		{
			name:   "unauthorized retains sign in URL",
			status: http.StatusUnauthorized,
			body:   `{"error":"unauthorized","signin_url":"https://ollama.com/signin/example"}`,
			assertError: func(t *testing.T, err error) {
				t.Helper()
				var authErr AuthorizationError
				if !errors.As(err, &authErr) {
					t.Fatalf("error = %T, want AuthorizationError", err)
				}
				if authErr.StatusCode != http.StatusUnauthorized || authErr.SigninURL != "https://ollama.com/signin/example" {
					t.Fatalf("authorization error = %#v", authErr)
				}
			},
		},
		{
			name:   "rate limit retains status",
			status: http.StatusTooManyRequests,
			body:   `{"error":"rate limit exceeded"}`,
			assertError: func(t *testing.T, err error) {
				t.Helper()
				var statusErr StatusError
				if !errors.As(err, &statusErr) {
					t.Fatalf("error = %T, want StatusError", err)
				}
				if statusErr.StatusCode != http.StatusTooManyRequests || statusErr.ErrorMessage != "rate limit exceeded" {
					t.Fatalf("status error = %#v", statusErr)
				}
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tt.status)
				_, _ = w.Write([]byte(tt.body))
			}))
			defer ts.Close()

			client := NewClient(&url.URL{Scheme: "http", Host: ts.Listener.Addr().String()}, http.DefaultClient)
			_, err := client.WebSearchExperimental(t.Context(), &WebSearchRequest{Query: "ollama"})
			if err == nil {
				t.Fatal("expected error")
			}
			tt.assertError(t, err)
		})
	}
}

func TestClientWebFetchExperimentalUsesLocalRoute(t *testing.T) {
	var gotPath string
	var gotMethod string
	var gotRequest WebFetchRequest
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		gotMethod = r.Method
		if err := json.NewDecoder(r.Body).Decode(&gotRequest); err != nil {
			t.Fatal(err)
		}
		if err := json.NewEncoder(w).Encode(WebFetchResponse{
			Title:   "Ollama",
			Content: "models",
			Links:   []string{"https://ollama.com/library"},
		}); err != nil {
			t.Fatal(err)
		}
	}))
	defer ts.Close()

	client := NewClient(&url.URL{Scheme: "http", Host: ts.Listener.Addr().String()}, http.DefaultClient)
	resp, err := client.WebFetchExperimental(t.Context(), &WebFetchRequest{URL: "https://ollama.com"})
	if err != nil {
		t.Fatal(err)
	}
	if gotMethod != http.MethodPost {
		t.Fatalf("method = %q, want POST", gotMethod)
	}
	if gotPath != "/api/experimental/web_fetch" {
		t.Fatalf("path = %q, want /api/experimental/web_fetch", gotPath)
	}
	if gotRequest.URL != "https://ollama.com" {
		t.Fatalf("request = %#v", gotRequest)
	}
	if resp.Title != "Ollama" || resp.Content != "models" {
		t.Fatalf("response = %#v", resp)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

type failingReader struct {
	data []byte
	err  error
}

func (r *failingReader) Read(p []byte) (int, error) {
	n := copy(p, r.data)
	r.data = r.data[n:]
	if len(r.data) > 0 {
		return n, nil
	}
	return n, r.err
}

func TestClientReplaysNestedToolArguments(t *testing.T) {
	const source = `{"id":9007199254740993,"rows":[{"z":-9007199254740993,"a":2,"price":1.234567890123456789}]}`
	const edited = `{"id":9007199254740993,"rows":[{"z":-9007199254740993,"a":"edited","price":1.234567890123456789,"new":3}]}`
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			captured := make(chan string, 1)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var request struct {
					Messages []struct {
						ToolCalls []struct {
							Function struct{ Arguments json.RawMessage }
						} `json:"tool_calls"`
					}
				}
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					http.Error(w, err.Error(), http.StatusBadRequest)
					return
				}
				if len(request.Messages) > 0 && len(request.Messages[0].ToolCalls) > 0 {
					captured <- string(request.Messages[0].ToolCalls[0].Function.Arguments)
				}
				fmt.Fprintln(w, `{"message":{"role":"assistant","tool_calls":[{"function":{"name":"edit","arguments":`+source+`}}]},"done":true}`)
			}))
			defer server.Close()
			base, err := url.Parse(server.URL)
			if err != nil {
				t.Fatal(err)
			}
			client := NewClient(base, server.Client())
			request := &ChatRequest{Model: "tool-test", Stream: &stream}
			err = client.Chat(t.Context(), request, func(resp ChatResponse) error {
				args := resp.Message.ToolCalls[0].Function.Arguments
				if args.String() != source {
					return fmt.Errorf("received arguments %s, want %s", args.String(), source)
				}
				rows, _ := args.Get("rows")
				obj := rows.([]any)[0].(map[string]any)
				obj["a"] = "edited"
				obj["new"] = 3
				request.Messages = []Message{resp.Message}
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
			if err := client.Chat(t.Context(), request, func(ChatResponse) error { return nil }); err != nil {
				t.Fatal(err)
			}
			select {
			case got := <-captured:
				if got != edited {
					t.Fatalf("replayed %s, want %s", got, edited)
				}
			default:
				t.Fatal("second request omitted the tool call")
			}
		})
	}
}
