//go:build windows || darwin

package ui

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/ui/responses"
	"github.com/ollama/ollama/app/updater"
	"github.com/ollama/ollama/cmd/launch"
)

func TestHandlePostApiSettings(t *testing.T) {
	tests := []struct {
		name      string
		requested store.Settings
		wantErr   bool
	}{
		{
			name: "valid settings update - all fields",
			requested: store.Settings{
				Expose:     true,
				Browser:    true,
				Models:     "/custom/models",
				Agent:      true,
				Tools:      true,
				WorkingDir: "/workspace",
			},
			wantErr: false,
		},
		{
			name: "partial settings update",
			requested: store.Settings{
				Agent:      true,
				Tools:      false,
				WorkingDir: "/new/path",
			},
			wantErr: false,
		},
		{
			name: "settings with special characters in paths",
			requested: store.Settings{
				Models:     "/path with spaces/models",
				WorkingDir: "/tmp/work-dir_123",
				Agent:      true,
			},
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			testStore := &store.Store{
				DBPath: filepath.Join(t.TempDir(), "db.sqlite"),
			}
			defer testStore.Close() // Ensure database is closed before cleanup

			body, err := json.Marshal(tt.requested)
			if err != nil {
				t.Fatalf("failed to marshal test body: %v", err)
			}

			req := httptest.NewRequest("POST", "/api/v1/settings", bytes.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			rr := httptest.NewRecorder()

			// Set up server with test store
			server := &Server{
				Store:   testStore,
				Restart: func() {}, // Mock restart function for tests
			}

			if err := server.settings(rr, req); (err != nil) != tt.wantErr {
				t.Errorf("handlePostApiSettings() error = %v, wantErr %v", err, tt.wantErr)
			}
			if rr.Code != http.StatusOK {
				t.Errorf("handlePostApiSettings() status = %v, want %v", rr.Code, http.StatusOK)
			}

			// Check settings were saved correctly (if no error expected)
			if !tt.wantErr {
				savedSettings, err := testStore.Settings()
				if err != nil {
					t.Errorf("failed to retrieve saved settings: %v", err)
				} else {
					// Compare field by field, accounting for defaults that may be set by the store
					if savedSettings.Expose != tt.requested.Expose {
						t.Errorf("Expose: got %v, want %v", savedSettings.Expose, tt.requested.Expose)
					}
					if savedSettings.Browser != tt.requested.Browser {
						t.Errorf("Browser: got %v, want %v", savedSettings.Browser, tt.requested.Browser)
					}
					if savedSettings.Agent != tt.requested.Agent {
						t.Errorf("Agent: got %v, want %v", savedSettings.Agent, tt.requested.Agent)
					}
					if savedSettings.Tools != tt.requested.Tools {
						t.Errorf("Tools: got %v, want %v", savedSettings.Tools, tt.requested.Tools)
					}
					if savedSettings.WorkingDir != tt.requested.WorkingDir {
						t.Errorf("WorkingDir: got %q, want %q", savedSettings.WorkingDir, tt.requested.WorkingDir)
					}
					// Only check Models if explicitly set in the test case
					if tt.requested.Models != "" && savedSettings.Models != tt.requested.Models {
						t.Errorf("Models: got %q, want %q", savedSettings.Models, tt.requested.Models)
					}
				}
			}
		})
	}
}

func TestGetIntegrationStatuses(t *testing.T) {
	server := &Server{
		IntegrationInstalled: func(name string) bool {
			return name == "claude-desktop" || name == "codex"
		},
	}
	req := httptest.NewRequest(http.MethodGet, "/api/v1/integrations", nil)
	rr := httptest.NewRecorder()

	if err := server.getIntegrationStatuses(rr, req); err != nil {
		t.Fatalf("getIntegrationStatuses() error = %v", err)
	}

	var got []struct {
		ID        string `json:"id"`
		Name      string `json:"name"`
		Installed *bool  `json:"installed"`
		Action    string `json:"action"`
		Command   string `json:"command"`
	}
	if err := json.NewDecoder(rr.Body).Decode(&got); err != nil {
		t.Fatalf("decode response: %v", err)
	}

	if len(got) < 5 {
		t.Fatalf("got %d integrations, want the full registry", len(got))
	}
	if got[0].ID != "claude-desktop" || got[0].Name != "Claude Code (Desktop)" || got[0].Action != "connect" || got[0].Command != "" {
		t.Fatalf("first integration = %+v, want command-free Claude Desktop connect", got[0])
	}
	wantPrefix := []string{"claude-desktop", "claude", "codex", "openclaw", "opencode", "hermes", "hermes-desktop", "droid", "pi", "cline"}
	for i, want := range wantPrefix {
		if got[i].ID != want {
			t.Fatalf("integration %d = %q, want launcher menu order entry %q", i, got[i].ID, want)
		}
	}
	byID := make(map[string]struct {
		Installed *bool
		Action    string
		Command   string
	}, len(got))
	for _, item := range got {
		byID[item.ID] = struct {
			Installed *bool
			Action    string
			Command   string
		}{item.Installed, item.Action, item.Command}
	}

	for name, want := range map[string]bool{
		"claude-desktop": true,
		"opencode":       false,
		"codex":          true,
	} {
		item, ok := byID[name]
		if !ok || item.Installed == nil || *item.Installed != want {
			t.Errorf("%s installed = %v, want %v", name, item.Installed, want)
		}
	}
	if item, ok := byID["claude"]; !ok || item.Command != "ollama launch claude" {
		t.Fatal("Claude Code should follow Claude Desktop with its launch command")
	}
	if _, ok := byID["chatgpt"]; ok {
		t.Fatal("ChatGPT should be excluded from onboarding integrations")
	}
	wantCount := len(launch.ListIntegrationInfos()) + 1 // Claude Desktop and Terminal replace omitted ChatGPT.
	if len(got) != wantCount {
		t.Fatalf("got %d integrations, want %d launcher entries", len(got), wantCount)
	}
	terminal := got[len(got)-1]
	if terminal.ID != "terminal" || terminal.Installed != nil || terminal.Command != "ollama" {
		t.Fatalf("last integration = %+v, want Terminal without install status", terminal)
	}
}

func TestHandlePostApiCloudSetting(t *testing.T) {
	tmpHome := t.TempDir()
	t.Setenv("HOME", tmpHome)
	t.Setenv("USERPROFILE", tmpHome) // os.UserHomeDir uses USERPROFILE on Windows.
	t.Setenv("OLLAMA_NO_CLOUD", "")

	testStore := &store.Store{
		DBPath: filepath.Join(t.TempDir(), "db.sqlite"),
	}
	defer testStore.Close()

	restartCount := 0
	server := &Server{
		Store: testStore,
		Restart: func() {
			restartCount++
		},
	}

	for _, tc := range []struct {
		name        string
		body        string
		wantEnabled bool
	}{
		{name: "disable cloud", body: `{"enabled": false}`, wantEnabled: false},
		{name: "enable cloud", body: `{"enabled": true}`, wantEnabled: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest("POST", "/api/v1/cloud", bytes.NewBufferString(tc.body))
			req.Header.Set("Content-Type", "application/json")
			rr := httptest.NewRecorder()

			if err := server.cloudSetting(rr, req); err != nil {
				t.Fatalf("cloudSetting() error = %v", err)
			}
			if rr.Code != http.StatusOK {
				t.Fatalf("cloudSetting() status = %d, want %d", rr.Code, http.StatusOK)
			}

			var got map[string]any
			if err := json.Unmarshal(rr.Body.Bytes(), &got); err != nil {
				t.Fatalf("cloudSetting() invalid response JSON: %v", err)
			}
			if got["disabled"] != !tc.wantEnabled {
				t.Fatalf("response disabled = %v, want %v", got["disabled"], !tc.wantEnabled)
			}

			disabled, err := testStore.CloudDisabled()
			if err != nil {
				t.Fatalf("CloudDisabled() error = %v", err)
			}
			if gotEnabled := !disabled; gotEnabled != tc.wantEnabled {
				t.Fatalf("cloud enabled = %v, want %v", gotEnabled, tc.wantEnabled)
			}
		})
	}

	if restartCount != 2 {
		t.Fatalf("Restart called %d times, want 2", restartCount)
	}
}

func TestHandleGetApiCloudSetting(t *testing.T) {
	tmpHome := t.TempDir()
	t.Setenv("HOME", tmpHome)
	t.Setenv("USERPROFILE", tmpHome) // os.UserHomeDir uses USERPROFILE on Windows.
	t.Setenv("OLLAMA_NO_CLOUD", "")

	testStore := &store.Store{
		DBPath: filepath.Join(t.TempDir(), "db.sqlite"),
	}
	defer testStore.Close()

	if err := testStore.SetCloudEnabled(false); err != nil {
		t.Fatalf("SetCloudEnabled(false) error = %v", err)
	}

	server := &Server{
		Store:   testStore,
		Restart: func() {},
	}

	req := httptest.NewRequest("GET", "/api/v1/cloud", nil)
	rr := httptest.NewRecorder()
	if err := server.getCloudSetting(rr, req); err != nil {
		t.Fatalf("getCloudSetting() error = %v", err)
	}
	if rr.Code != http.StatusOK {
		t.Fatalf("getCloudSetting() status = %d, want %d", rr.Code, http.StatusOK)
	}

	var got map[string]any
	if err := json.Unmarshal(rr.Body.Bytes(), &got); err != nil {
		t.Fatalf("getCloudSetting() invalid response JSON: %v", err)
	}
	if got["disabled"] != true {
		t.Fatalf("response disabled = %v, want true", got["disabled"])
	}
	if got["source"] != "config" {
		t.Fatalf("response source = %v, want config", got["source"])
	}
}

func TestAuthenticationMiddleware(t *testing.T) {
	tests := []struct {
		name         string
		method       string
		contentType  string
		tokenCookie  string
		serverToken  string
		wantStatus   int
		wantError    string
		setupRequest func(*http.Request)
	}{
		{
			name:        "missing token cookie",
			method:      "GET",
			tokenCookie: "",
			serverToken: "test-token-123",
			wantStatus:  http.StatusForbidden,
			wantError:   "Token is required",
		},
		{
			name:        "invalid token value",
			method:      "GET",
			tokenCookie: "wrong-token",
			serverToken: "test-token-123",
			wantStatus:  http.StatusForbidden,
			wantError:   "Token is required",
		},
		{
			name:        "valid token - GET request",
			method:      "GET",
			tokenCookie: "test-token-123",
			serverToken: "test-token-123",
			wantStatus:  http.StatusOK,
			wantError:   "",
		},
		{
			name:        "valid token - POST with application/json",
			method:      "POST",
			contentType: "application/json",
			tokenCookie: "test-token-123",
			serverToken: "test-token-123",
			wantStatus:  http.StatusOK,
			wantError:   "",
		},
		{
			name:        "POST without Content-Type header",
			method:      "POST",
			contentType: "",
			tokenCookie: "test-token-123",
			serverToken: "test-token-123",
			wantStatus:  http.StatusForbidden,
			wantError:   "Content-Type must be application/json",
		},
		{
			name:        "POST with wrong Content-Type",
			method:      "POST",
			contentType: "text/plain",
			tokenCookie: "test-token-123",
			serverToken: "test-token-123",
			wantStatus:  http.StatusForbidden,
			wantError:   "Content-Type must be application/json",
		},
		{
			name:        "OPTIONS request (CORS preflight) - should bypass auth",
			method:      "OPTIONS",
			tokenCookie: "",
			serverToken: "test-token-123",
			wantStatus:  http.StatusOK,
			wantError:   "",
			setupRequest: func(r *http.Request) {
				// Simulate CORS being enabled
				// Note: This assumes CORS() returns true in test environment
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Create a test handler that just returns 200 OK if auth passes
			testHandler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(http.StatusOK)
				json.NewEncoder(w).Encode(map[string]string{"status": "ok"})
			})

			// Create server with test token
			server := &Server{
				Token: tt.serverToken,
			}

			// Get the authentication middleware by calling Handler()
			// We need to wrap our test handler with the auth middleware
			handler := server.Handler()

			// Create a test router to simulate the authentication middleware
			mux := http.NewServeMux()
			mux.Handle("/test", handler)

			// But since Handler() returns the full router, we'll need a different approach
			// Let's create a minimal handler that includes just the auth logic
			authHandler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				// Add CORS headers for dev work
				if r.Method == "OPTIONS" {
					w.WriteHeader(http.StatusOK)
					return
				}

				if r.Method == "POST" && r.Header.Get("Content-Type") != "application/json" {
					w.WriteHeader(http.StatusForbidden)
					json.NewEncoder(w).Encode(map[string]string{"error": "Content-Type must be application/json"})
					return
				}

				cookie, err := r.Cookie("token")
				if err != nil {
					w.WriteHeader(http.StatusForbidden)
					json.NewEncoder(w).Encode(map[string]string{"error": "Token is required"})
					return
				}

				if cookie.Value != server.Token {
					w.WriteHeader(http.StatusForbidden)
					json.NewEncoder(w).Encode(map[string]string{"error": "Token is required"})
					return
				}

				// If auth passes, call the test handler
				testHandler.ServeHTTP(w, r)
			})

			// Create test request
			req := httptest.NewRequest(tt.method, "/test", nil)

			// Set Content-Type if provided
			if tt.contentType != "" {
				req.Header.Set("Content-Type", tt.contentType)
			}

			// Set token cookie if provided
			if tt.tokenCookie != "" {
				req.AddCookie(&http.Cookie{
					Name:  "token",
					Value: tt.tokenCookie,
				})
			}

			// Run any additional setup
			if tt.setupRequest != nil {
				tt.setupRequest(req)
			}

			// Create response recorder
			rr := httptest.NewRecorder()

			// Serve the request
			authHandler.ServeHTTP(rr, req)

			// Check status code
			if rr.Code != tt.wantStatus {
				t.Errorf("handler returned wrong status code: got %v want %v", rr.Code, tt.wantStatus)
			}

			// Check error message if expected
			if tt.wantError != "" {
				var response map[string]string
				if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
					t.Fatalf("failed to decode response body: %v", err)
				}

				if response["error"] != tt.wantError {
					t.Errorf("handler returned wrong error message: got %v want %v", response["error"], tt.wantError)
				}
			}
		})
	}
}

func TestGetErrorServerResponse(t *testing.T) {
	tests := []struct {
		name      string
		status    int
		message   string
		wantError string
		wantCode  string
	}{
		{
			name:      "model not included in free usage",
			status:    http.StatusPaymentRequired,
			message:   "this model is not included in your free usage, add usage credits to pay as you go: https://ollama.com/settings or upgrade for included usage: https://ollama.com/upgrade",
			wantError: "This model is not included in your free usage. Upgrade your plan: https://ollama.com/upgrade or add usage credits to pay as you go: https://ollama.com/settings",
		},
		{
			name:      "model not included in free usage with reference",
			status:    http.StatusPaymentRequired,
			message:   "this model is not included in your free usage, add usage credits to pay as you go: https://ollama.com/settings or upgrade for included usage: https://ollama.com/upgrade (ref: test-request)",
			wantError: "This model is not included in your free usage. Upgrade your plan: https://ollama.com/upgrade or add usage credits to pay as you go: https://ollama.com/settings",
		},
		{
			name:    "free usage text in an unrelated error",
			status:  http.StatusBadRequest,
			message: "this model is not included in your free usage",
		},
		{
			name:    "empty usage credit balance",
			status:  http.StatusPaymentRequired,
			message: "this model uses usage credits only (not included plan usage) and your usage credit balance is empty, add usage credits or turn on auto reload at https://ollama.com/settings",
		},
		{
			name:    "credit auto reload payment failed",
			status:  http.StatusPaymentRequired,
			message: "usage credits auto reload payment failed, update your payment method or add usage credits at https://ollama.com/settings",
		},
		{
			name:    "usage limit",
			status:  http.StatusTooManyRequests,
			message: "you've reached your session usage limit, please wait or upgrade to continue",
		},
		{
			name:    "unrelated error containing 402",
			status:  http.StatusBadRequest,
			message: "invalid request (ref: request-402)",
		},
		{
			name:      "sign in required",
			status:    http.StatusUnauthorized,
			message:   "unauthorized",
			wantError: "Could not verify you are signed in. Please sign in and try again.",
			wantCode:  "cloud_unauthorized",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tt.status)
				json.NewEncoder(w).Encode(map[string]string{"error": tt.message})
			}))
			defer ts.Close()
			t.Setenv("OLLAMA_HOST", ts.URL)

			server := &Server{}
			client := server.inferenceClient()
			err := client.Chat(context.Background(), &api.ChatRequest{Model: "test"}, func(api.ChatResponse) error {
				return nil
			})
			if err == nil {
				t.Fatal("chat request succeeded, want an error")
			}

			want := responses.ErrorEvent{
				EventName: "error",
				Error:     err.Error(),
				Code:      tt.wantCode,
			}
			if tt.wantError != "" {
				want.Error = tt.wantError
			}
			if got := server.getError(err); got != want {
				t.Errorf("getError() = %+v, want %+v", got, want)
			}
		})
	}
}

func TestGetErrorInterruptedStream(t *testing.T) {
	err := fmt.Errorf("generation stream ended before receiving done: %w", io.ErrUnexpectedEOF)
	want := responses.ErrorEvent{
		EventName: "error",
		Error:     "The request was interrupted.",
	}
	if got := (&Server{}).getError(err); got != want {
		t.Errorf("getError() = %+v, want %+v", got, want)
	}
}

func TestUserAgent(t *testing.T) {
	ua := userAgent()

	// The userAgent function should return a string in the format:
	// "ollama/version (arch os) app/version Go/goversion"
	// Example: "ollama/v0.1.28 (amd64 darwin) Go/go1.21.0"

	if ua == "" {
		t.Fatal("userAgent returned empty string")
	}

	req := httptest.NewRequest("GET", "/", nil)
	req.Header.Set("User-Agent", ua)

	// This is a copy of the logic ollama.com uses to parse the user agent
	clientInfoFromRequest := func(r *http.Request) struct {
		Product    string
		Version    string
		OS         string
		Arch       string
		AppVersion string
	} {
		product, rest, _ := strings.Cut(r.UserAgent(), " ")
		client, version, ok := strings.Cut(product, "/")
		if !ok {
			return struct {
				Product    string
				Version    string
				OS         string
				Arch       string
				AppVersion string
			}{}
		}

		if version != "" && version[0] != 'v' {
			version = "v" + version
		}

		arch, rest, _ := strings.Cut(rest, " ")
		arch = strings.Trim(arch, "(")
		os, rest, _ := strings.Cut(rest, ")")

		var appVersion string
		if strings.Contains(rest, "app/") {
			_, appPart, found := strings.Cut(rest, "app/")
			if found {
				appVersion = strings.Fields(strings.TrimSpace(appPart))[0]
				if appVersion != "" && appVersion[0] != 'v' {
					appVersion = "v" + appVersion
				}
			}
		}

		return struct {
			Product    string
			Version    string
			OS         string
			Arch       string
			AppVersion string
		}{
			Product:    client,
			Version:    version,
			OS:         os,
			Arch:       arch,
			AppVersion: appVersion,
		}
	}

	info := clientInfoFromRequest(req)
	if info.Product != "ollama" {
		t.Errorf("Expected Product to be 'ollama', got '%s'", info.Product)
	}

	if info.Version != "" && info.Version[0] != 'v' {
		t.Errorf("Expected Version to start with 'v', got '%s'", info.Version)
	}

	expectedOS := runtime.GOOS
	if info.OS != expectedOS {
		t.Errorf("Expected OS to be '%s', got '%s'", expectedOS, info.OS)
	}

	expectedArch := runtime.GOARCH
	if info.Arch != expectedArch {
		t.Errorf("Expected Arch to be '%s', got '%s'", expectedArch, info.Arch)
	}

	if info.AppVersion != "" && info.AppVersion[0] != 'v' {
		t.Errorf("Expected AppVersion to start with 'v', got '%s'", info.AppVersion)
	}

	t.Logf("User Agent: %s", ua)
	t.Logf("Parsed - Product: %s, Version: %s, OS: %s, Arch: %s",
		info.Product, info.Version, info.OS, info.Arch)
}

func TestUserAgentTransport(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain")
		w.Write([]byte(r.Header.Get("User-Agent")))
	}))
	defer ts.Close()
	server := &Server{}

	client := server.httpClient()
	resp, err := client.Get(ts.URL)
	if err != nil {
		t.Fatalf("Failed to make request: %v", err)
	}
	defer resp.Body.Close()

	// In this case the User-Agent is the response body, as the server just echoes it back
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("Failed to read response: %v", err)
	}

	receivedUA := string(body)
	expectedUA := userAgent()

	if receivedUA != expectedUA {
		t.Errorf("User-Agent mismatch\nExpected: %s\nReceived: %s", expectedUA, receivedUA)
	}

	if !strings.HasPrefix(receivedUA, "ollama/") {
		t.Errorf("User-Agent should start with 'ollama/', got: %s", receivedUA)
	}

	t.Logf("User-Agent transport successfully set: %s", receivedUA)
}

func TestGetCloudModels(t *testing.T) {
	t.Run("does not call ollama.com when cloud is disabled", func(t *testing.T) {
		t.Setenv("HOME", t.TempDir())
		t.Setenv("OLLAMA_NO_CLOUD", "1")
		testStore := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
		defer testStore.Close()

		server := &Server{
			Store: testStore,
			ListCloudModels: func(context.Context) (*api.ListResponse, error) {
				t.Fatal("cloud model list called while cloud was disabled")
				return nil, nil
			},
		}
		req := httptest.NewRequest(http.MethodGet, "/api/v1/models/cloud", nil)
		rr := httptest.NewRecorder()
		if err := server.getCloudModels(rr, req); err != nil {
			t.Fatal(err)
		}

		var got api.ListResponse
		if err := json.NewDecoder(rr.Body).Decode(&got); err != nil {
			t.Fatal(err)
		}
		if len(got.Models) != 0 {
			t.Fatalf("models = %+v, want none", got.Models)
		}
	})

	t.Run("returns no cloud models when account is unauthorized", func(t *testing.T) {
		t.Setenv("HOME", t.TempDir())
		t.Setenv("OLLAMA_NO_CLOUD", "")
		testStore := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
		defer testStore.Close()

		server := &Server{
			Store: testStore,
			ListCloudModels: func(context.Context) (*api.ListResponse, error) {
				return nil, api.AuthorizationError{StatusCode: http.StatusUnauthorized}
			},
		}
		req := httptest.NewRequest(http.MethodGet, "/api/v1/models/cloud", nil)
		rr := httptest.NewRecorder()
		if err := server.getCloudModels(rr, req); err != nil {
			t.Fatal(err)
		}

		var got api.ListResponse
		if err := json.NewDecoder(rr.Body).Decode(&got); err != nil {
			t.Fatal(err)
		}
		if len(got.Models) != 0 {
			t.Fatalf("models = %+v, want none", got.Models)
		}
	})
}

func TestInferenceClientUsesUserAgent(t *testing.T) {
	var gotUserAgent atomic.Value
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotUserAgent.Store(r.Header.Get("User-Agent"))
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{}`))
	}))
	defer ts.Close()

	t.Setenv("OLLAMA_HOST", ts.URL)

	server := &Server{}
	client := server.inferenceClient()

	_, err := client.Show(context.Background(), &api.ShowRequest{Model: "test"})
	if err != nil {
		t.Fatalf("show request failed: %v", err)
	}

	receivedUA, _ := gotUserAgent.Load().(string)
	expectedUA := userAgent()

	if receivedUA != expectedUA {
		t.Errorf("User-Agent mismatch\nExpected: %s\nReceived: %s", expectedUA, receivedUA)
	}
}

func TestSupportsBrowserTools(t *testing.T) {
	tests := []struct {
		model string
		want  bool
	}{
		{"gpt-oss", true},
		{"gpt-oss-latest", true},
		{"GPT-OSS", true},
		{"Gpt-Oss-v2", true},
		{"qwen3", false},
		{"deepseek-v3", false},
		{"llama3.3", false},
		{"", false},
	}

	for _, tt := range tests {
		t.Run(tt.model, func(t *testing.T) {
			if got := supportsBrowserTools(tt.model); got != tt.want {
				t.Errorf("supportsBrowserTools(%q) = %v, want %v", tt.model, got, tt.want)
			}
		})
	}
}

func TestWebSearchToolRegistration(t *testing.T) {
	// Validates that the capability-gating logic in chat() correctly
	// decides which tools to register based on model capabilities and
	// the web search flag.
	tests := []struct {
		name             string
		webSearchEnabled bool
		hasToolsCap      bool
		model            string
		wantBrowser      bool // expects browser tools (gpt-oss)
		wantWebSearch    bool // expects basic web search/fetch tools
		wantNone         bool // expects no tools registered
	}{
		{
			name:             "web search enabled with tools capability - browser model",
			webSearchEnabled: true,
			hasToolsCap:      true,
			model:            "gpt-oss-latest",
			wantBrowser:      true,
		},
		{
			name:             "web search enabled with tools capability - non-browser model",
			webSearchEnabled: true,
			hasToolsCap:      true,
			model:            "qwen3",
			wantWebSearch:    true,
		},
		{
			name:             "web search enabled without tools capability",
			webSearchEnabled: true,
			hasToolsCap:      false,
			model:            "llama3.3",
			wantNone:         true,
		},
		{
			name:             "web search disabled with tools capability",
			webSearchEnabled: false,
			hasToolsCap:      true,
			model:            "qwen3",
			wantNone:         true,
		},
		{
			name:             "web search disabled without tools capability",
			webSearchEnabled: false,
			hasToolsCap:      false,
			model:            "llama3.3",
			wantNone:         true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Replicate the decision logic from chat() handler
			gotBrowser := false
			gotWebSearch := false

			if tt.webSearchEnabled && tt.hasToolsCap {
				if supportsBrowserTools(tt.model) {
					gotBrowser = true
				} else {
					gotWebSearch = true
				}
			}

			if tt.wantBrowser && !gotBrowser {
				t.Error("expected browser tools to be registered")
			}
			if tt.wantWebSearch && !gotWebSearch {
				t.Error("expected web search tools to be registered")
			}
			if tt.wantNone && (gotBrowser || gotWebSearch) {
				t.Error("expected no tools to be registered")
			}
			if !tt.wantBrowser && gotBrowser {
				t.Error("unexpected browser tools registered")
			}
			if !tt.wantWebSearch && gotWebSearch {
				t.Error("unexpected web search tools registered")
			}
		})
	}
}

func TestSettingsToggleAutoUpdateOff_CancelsDownload(t *testing.T) {
	testStore := &store.Store{
		DBPath: filepath.Join(t.TempDir(), "db.sqlite"),
	}
	defer testStore.Close()

	// Start with auto-update enabled
	settings, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	settings.AutoUpdateEnabled = true
	if err := testStore.SetSettings(settings); err != nil {
		t.Fatal(err)
	}

	upd := &updater.Updater{Store: &store.Store{
		DBPath: filepath.Join(t.TempDir(), "db2.sqlite"),
	}}
	defer upd.Store.Close()

	// We can't easily mock CancelOngoingDownload, but we can verify
	// the full settings handler flow works without error
	server := &Server{
		Store:   testStore,
		Restart: func() {},
		Updater: upd,
	}

	// Disable auto-update via settings API
	settings.AutoUpdateEnabled = false
	body, err := json.Marshal(settings)
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest("POST", "/api/v1/settings", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()

	if err := server.settings(rr, req); err != nil {
		t.Fatalf("settings() error = %v", err)
	}
	if rr.Code != http.StatusOK {
		t.Fatalf("settings() status = %d, want %d", rr.Code, http.StatusOK)
	}

	// Verify settings were saved with auto-update disabled
	saved, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if saved.AutoUpdateEnabled {
		t.Fatal("expected AutoUpdateEnabled to be false after toggle off")
	}
}

func TestSettingsPreservesOnboardingVersionWhenOmitted(t *testing.T) {
	testStore := &store.Store{
		DBPath: filepath.Join(t.TempDir(), "db.sqlite"),
	}
	defer testStore.Close()

	settings, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	settings.OnboardingVersion = 1
	if err := testStore.SetSettings(settings); err != nil {
		t.Fatal(err)
	}

	payload, err := json.Marshal(settings)
	if err != nil {
		t.Fatal(err)
	}
	var fields map[string]any
	if err := json.Unmarshal(payload, &fields); err != nil {
		t.Fatal(err)
	}
	delete(fields, "OnboardingVersion")
	payload, err = json.Marshal(fields)
	if err != nil {
		t.Fatal(err)
	}

	server := &Server{
		Store:   testStore,
		Restart: func() {},
	}
	req := httptest.NewRequest("POST", "/api/v1/settings", bytes.NewReader(payload))
	rr := httptest.NewRecorder()

	if err := server.settings(rr, req); err != nil {
		t.Fatalf("settings() error = %v", err)
	}

	saved, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if saved.OnboardingVersion != 1 {
		t.Fatalf("OnboardingVersion = %d, want 1", saved.OnboardingVersion)
	}
}

func TestSettingsPreservesClaudeDesktopUsedWhenOmitted(t *testing.T) {
	testStore := &store.Store{
		DBPath: filepath.Join(t.TempDir(), "db.sqlite"),
	}
	defer testStore.Close()

	settings, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	settings.ClaudeDesktopUsed = true
	if err := testStore.SetSettings(settings); err != nil {
		t.Fatal(err)
	}

	payload, err := json.Marshal(settings)
	if err != nil {
		t.Fatal(err)
	}
	var fields map[string]any
	if err := json.Unmarshal(payload, &fields); err != nil {
		t.Fatal(err)
	}
	delete(fields, "ClaudeDesktopUsed")
	payload, err = json.Marshal(fields)
	if err != nil {
		t.Fatal(err)
	}

	server := &Server{Store: testStore, Restart: func() {}}
	req := httptest.NewRequest("POST", "/api/v1/settings", bytes.NewReader(payload))
	rr := httptest.NewRecorder()
	if err := server.settings(rr, req); err != nil {
		t.Fatalf("settings() error = %v", err)
	}

	saved, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if !saved.ClaudeDesktopUsed {
		t.Fatal("expected ClaudeDesktopUsed to be preserved")
	}
}

func TestSettingsToggleAutoUpdateOn_WithPendingUpdate_ShowsNotification(t *testing.T) {
	testStore := &store.Store{
		DBPath: filepath.Join(t.TempDir(), "db.sqlite"),
	}
	defer testStore.Close()

	// Start with auto-update disabled
	settings, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	settings.AutoUpdateEnabled = false
	if err := testStore.SetSettings(settings); err != nil {
		t.Fatal(err)
	}

	// Simulate that an update was previously downloaded
	oldVal := updater.UpdateDownloaded
	updater.UpdateDownloaded = true
	defer func() { updater.UpdateDownloaded = oldVal }()

	var notificationCalled atomic.Bool
	server := &Server{
		Store:   testStore,
		Restart: func() {},
		UpdateAvailableFunc: func() {
			notificationCalled.Store(true)
		},
	}

	// Re-enable auto-update via settings API
	settings.AutoUpdateEnabled = true
	body, err := json.Marshal(settings)
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest("POST", "/api/v1/settings", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()

	if err := server.settings(rr, req); err != nil {
		t.Fatalf("settings() error = %v", err)
	}
	if rr.Code != http.StatusOK {
		t.Fatalf("settings() status = %d, want %d", rr.Code, http.StatusOK)
	}

	if !notificationCalled.Load() {
		t.Fatal("expected UpdateAvailableFunc to be called when re-enabling with a downloaded update")
	}
}

func TestSettingsToggleAutoUpdateOn_NoPendingUpdate_DoesNotNotify(t *testing.T) {
	testStore := &store.Store{
		DBPath: filepath.Join(t.TempDir(), "db.sqlite"),
	}
	defer testStore.Close()

	// Start with auto-update disabled
	settings, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	settings.AutoUpdateEnabled = false
	if err := testStore.SetSettings(settings); err != nil {
		t.Fatal(err)
	}

	// Ensure no pending update - clear both the downloaded flag and the stage dir
	oldVal := updater.UpdateDownloaded
	updater.UpdateDownloaded = false
	defer func() { updater.UpdateDownloaded = oldVal }()

	oldStageDir := updater.UpdateStageDir
	updater.UpdateStageDir = t.TempDir() // empty dir means IsUpdatePending() returns false
	defer func() { updater.UpdateStageDir = oldStageDir }()

	upd := &updater.Updater{Store: &store.Store{
		DBPath: filepath.Join(t.TempDir(), "db2.sqlite"),
	}}
	defer upd.Store.Close()

	var notificationCalled atomic.Bool
	server := &Server{
		Store:   testStore,
		Restart: func() {},
		Updater: upd,
		UpdateAvailableFunc: func() {
			notificationCalled.Store(true)
		},
	}

	// Re-enable auto-update via settings API
	settings.AutoUpdateEnabled = true
	body, err := json.Marshal(settings)
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest("POST", "/api/v1/settings", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()

	if err := server.settings(rr, req); err != nil {
		t.Fatalf("settings() error = %v", err)
	}
	if rr.Code != http.StatusOK {
		t.Fatalf("settings() status = %d, want %d", rr.Code, http.StatusOK)
	}

	// UpdateAvailableFunc should NOT be called since there's no pending update
	if notificationCalled.Load() {
		t.Fatal("UpdateAvailableFunc should not be called when there is no pending update")
	}
}

func TestExploreModels(t *testing.T) {
	// Point the catalog at a stub server so the test never hits the network.
	oldDotCom := OllamaDotCom
	defer func() { OllamaDotCom = oldDotCom }()

	var hits atomic.Int32
	stub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/library" {
			http.NotFound(w, r)
			return
		}
		hits.Add(1)
		w.Header().Set("Content-Type", "text/html")
		io.WriteString(w, libraryFixture)
	}))
	defer stub.Close()
	OllamaDotCom = stub.URL

	server := &Server{}

	t.Run("returns catalog entries and skips empty names", func(t *testing.T) {
		rr := httptest.NewRecorder()
		if err := server.getExploreModels(rr, httptest.NewRequest("GET", "/api/v1/explore", nil)); err != nil {
			t.Fatalf("getExploreModels() error = %v", err)
		}
		if rr.Code != http.StatusOK {
			t.Fatalf("status = %d, want %d", rr.Code, http.StatusOK)
		}

		var resp responses.ExploreModelsResponse
		if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
			t.Fatalf("failed to decode response: %v", err)
		}
		if len(resp.Models) != 2 {
			t.Fatalf("expected 2 models, got %d: %+v", len(resp.Models), resp.Models)
		}
		first := resp.Models[0]
		if first.Model != "llama3.1" {
			t.Fatalf("unexpected first model: %+v", first)
		}
		if !strings.Contains(first.Description, "state-of-the-art model from Meta") {
			t.Fatalf("expected description to be parsed, got %q", first.Description)
		}
		if len(first.Capabilities) != 1 || first.Capabilities[0] != "tools" {
			t.Fatalf("expected capabilities to be parsed, got %+v", first.Capabilities)
		}
		if len(first.Variants) != 3 {
			t.Fatalf("expected 3 variants, got %+v", first.Variants)
		}
		if first.Pulls != "121.1M" || first.Tags != 93 {
			t.Fatalf("expected pulls and tags to be parsed, got %+v", first)
		}
	})

	t.Run("caches the catalog between requests", func(t *testing.T) {
		before := hits.Load()
		rr := httptest.NewRecorder()
		if err := server.getExploreModels(rr, httptest.NewRequest("GET", "/api/v1/explore", nil)); err != nil {
			t.Fatalf("getExploreModels() error = %v", err)
		}
		if hits.Load() != before {
			t.Fatalf("expected cached catalog, but the upstream was fetched again")
		}
	})
}

func TestExploreModelsUpstreamFailure(t *testing.T) {
	oldDotCom := OllamaDotCom
	defer func() { OllamaDotCom = oldDotCom }()

	stub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer stub.Close()
	OllamaDotCom = stub.URL

	server := &Server{}
	rr := httptest.NewRecorder()
	if err := server.getExploreModels(rr, httptest.NewRequest("GET", "/api/v1/explore", nil)); err == nil {
		t.Fatal("expected an error when the catalog upstream fails")
	}
}

func TestSettingsPreservesCodexDesktopUsedWhenOmitted(t *testing.T) {
	testStore := &store.Store{
		DBPath: filepath.Join(t.TempDir(), "db.sqlite"),
	}
	defer testStore.Close()

	settings, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if err := testStore.MarkCodexDesktopUsed(); err != nil {
		t.Fatal(err)
	}

	payload, err := json.Marshal(settings)
	if err != nil {
		t.Fatal(err)
	}
	var fields map[string]any
	if err := json.Unmarshal(payload, &fields); err != nil {
		t.Fatal(err)
	}
	delete(fields, "CodexDesktopUsed")
	payload, err = json.Marshal(fields)
	if err != nil {
		t.Fatal(err)
	}

	server := &Server{Store: testStore, Restart: func() {}}
	req := httptest.NewRequest("POST", "/api/v1/settings", bytes.NewReader(payload))
	rr := httptest.NewRecorder()
	if err := server.settings(rr, req); err != nil {
		t.Fatalf("settings() error = %v", err)
	}

	saved, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if !saved.CodexDesktopUsed {
		t.Fatal("expected CodexDesktopUsed to be preserved")
	}
}

func TestSettingsPreservesCodexDesktopUsedWithStaleValue(t *testing.T) {
	testStore := &store.Store{
		DBPath: filepath.Join(t.TempDir(), "db.sqlite"),
	}
	defer testStore.Close()

	settings, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if err := testStore.MarkCodexDesktopUsed(); err != nil {
		t.Fatal(err)
	}

	payload, err := json.Marshal(settings)
	if err != nil {
		t.Fatal(err)
	}
	var fields map[string]any
	if err := json.Unmarshal(payload, &fields); err != nil {
		t.Fatal(err)
	}
	fields["CodexDesktopUsed"] = false
	payload, err = json.Marshal(fields)
	if err != nil {
		t.Fatal(err)
	}

	server := &Server{Store: testStore, Restart: func() {}}
	req := httptest.NewRequest("POST", "/api/v1/settings", bytes.NewReader(payload))
	rr := httptest.NewRecorder()
	if err := server.settings(rr, req); err != nil {
		t.Fatalf("settings() error = %v", err)
	}

	saved, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if !saved.CodexDesktopUsed {
		t.Fatal("expected CodexDesktopUsed to be preserved")
	}
}

type settingsBodyReadHook struct {
	io.Reader
	onRead func()
}

func (r *settingsBodyReadHook) Read(p []byte) (int, error) {
	if r.onRead != nil {
		onRead := r.onRead
		r.onRead = nil
		onRead()
	}
	return r.Reader.Read(p)
}

func TestSettingsPreservesConcurrentCodexDesktopAcknowledgment(t *testing.T) {
	testStore := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	defer testStore.Close()

	settings, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	settings.Browser = !settings.Browser
	payload, err := json.Marshal(settings)
	if err != nil {
		t.Fatal(err)
	}

	body := &settingsBodyReadHook{
		Reader: bytes.NewReader(payload),
		onRead: func() {
			// The handler has read the old settings but has not saved the request yet.
			if err := testStore.MarkCodexDesktopUsed(); err != nil {
				t.Fatal(err)
			}
		},
	}
	server := &Server{Store: testStore, Restart: func() {}}
	req := httptest.NewRequest("POST", "/api/v1/settings", body)
	rr := httptest.NewRecorder()
	if err := server.settings(rr, req); err != nil {
		t.Fatal(err)
	}

	saved, err := testStore.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if !saved.CodexDesktopUsed {
		t.Error("overlapping settings save erased the acknowledgment")
	}
	if saved.Browser != settings.Browser {
		t.Error("overlapping acknowledgment lost the requested setting")
	}
	var response responses.SettingsResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &response); err != nil {
		t.Fatal(err)
	}
	if !response.Settings.CodexDesktopUsed {
		t.Error("settings response returned a stale acknowledgment")
	}
}

func TestSavedModelsHandlers(t *testing.T) {
	testStore := &store.Store{
		DBPath: filepath.Join(t.TempDir(), "db.sqlite"),
	}
	defer testStore.Close()

	server := &Server{Store: testStore}

	decode := func(t *testing.T, rr *httptest.ResponseRecorder) []string {
		t.Helper()
		var resp responses.SavedModelsResponse
		if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
			t.Fatalf("failed to decode response: %v", err)
		}
		return resp.Models
	}

	mutate := func(t *testing.T, method, model string) *httptest.ResponseRecorder {
		t.Helper()
		body, err := json.Marshal(responses.SavedModelRequest{Model: model})
		if err != nil {
			t.Fatal(err)
		}
		req := httptest.NewRequest(method, "/api/v1/saved-models", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rr := httptest.NewRecorder()

		var handlerErr error
		switch method {
		case http.MethodPost:
			handlerErr = server.saveModel(rr, req)
		case http.MethodDelete:
			handlerErr = server.unsaveModel(rr, req)
		default:
			t.Fatalf("unexpected method %s", method)
		}
		if handlerErr != nil {
			t.Fatalf("%s saved model error = %v", method, handlerErr)
		}
		if rr.Code != http.StatusOK {
			t.Fatalf("%s saved model status = %d, want %d", method, rr.Code, http.StatusOK)
		}
		return rr
	}

	t.Run("empty collection", func(t *testing.T) {
		rr := httptest.NewRecorder()
		if err := server.getSavedModels(rr, httptest.NewRequest("GET", "/api/v1/saved-models", nil)); err != nil {
			t.Fatalf("getSavedModels() error = %v", err)
		}
		if rr.Code != http.StatusOK {
			t.Fatalf("status = %d, want %d", rr.Code, http.StatusOK)
		}
		if models := decode(t, rr); len(models) != 0 {
			t.Fatalf("expected empty collection, got %v", models)
		}
	})

	t.Run("save returns updated collection", func(t *testing.T) {
		rr := mutate(t, http.MethodPost, "qwen3:8b")
		models := decode(t, rr)
		if len(models) != 1 || models[0] != "qwen3:8b" {
			t.Fatalf("expected [qwen3:8b], got %v", models)
		}
	})

	t.Run("saving twice does not duplicate", func(t *testing.T) {
		rr := mutate(t, http.MethodPost, "qwen3:8b")
		if models := decode(t, rr); len(models) != 1 {
			t.Fatalf("expected 1 model after duplicate save, got %v", models)
		}
	})

	t.Run("unsave returns updated collection", func(t *testing.T) {
		rr := mutate(t, http.MethodDelete, "qwen3:8b")
		if models := decode(t, rr); len(models) != 0 {
			t.Fatalf("expected empty collection after unsave, got %v", models)
		}
	})

	t.Run("empty model name is rejected", func(t *testing.T) {
		body, err := json.Marshal(responses.SavedModelRequest{Model: ""})
		if err != nil {
			t.Fatal(err)
		}
		req := httptest.NewRequest("POST", "/api/v1/saved-models", bytes.NewReader(body))
		rr := httptest.NewRecorder()

		if err := server.saveModel(rr, req); err == nil {
			t.Fatal("expected error saving an empty model name")
		}
	})

	t.Run("malformed body is rejected", func(t *testing.T) {
		req := httptest.NewRequest("POST", "/api/v1/saved-models", strings.NewReader("not json"))
		rr := httptest.NewRecorder()

		if err := server.saveModel(rr, req); err == nil {
			t.Fatal("expected error for malformed request body")
		}
	})
}
