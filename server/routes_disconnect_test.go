package server

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
)

// disconnectedWriter is the response to a client that has disconnected.
type disconnectedWriter struct {
	*httptest.ResponseRecorder
}

func (disconnectedWriter) CloseNotify() <-chan bool {
	gone := make(chan bool)
	close(gone)
	return gone
}

type clientKey struct{}

// serveDisconnected runs handler for a client that is gone before the stream
// starts, then gives its gin context to another request, as gin does.
func serveDisconnected(t *testing.T, handler gin.HandlerFunc, body string) (disconnect context.CancelFunc) {
	t.Helper()
	ctx, disconnect := context.WithCancel(context.WithValue(t.Context(), clientKey{}, true))
	c, _ := gin.CreateTestContext(disconnectedWriter{httptest.NewRecorder()})
	c.Request = httptest.NewRequestWithContext(ctx, http.MethodPost, "/", strings.NewReader(body))

	// With one thread, the goroutine that handler starts runs only after c is reused.
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	handler(c)
	c.Request = httptest.NewRequestWithContext(t.Context(), http.MethodGet, "/", nil)
	return disconnect
}

// Completion and Chat hold a runner slot until they return, so what they still
// send after the client disconnects must not block.
func TestStreamDisconnectReleasesRunner(t *testing.T) {
	gin.SetMode(gin.TestMode)

	for _, tt := range []struct {
		name       string
		handler    func(*Server, *gin.Context)
		body       string
		goTemplate string
	}{
		{"generate", (*Server).GenerateHandler, `{"model":"test","prompt":"hi"}`, "1"},
		{"chat", (*Server).ChatHandler, `{"model":"test","messages":[{"role":"user","content":"hi"}]}`, "1"},
		{"native chat", (*Server).ChatHandler, `{"model":"test","messages":[{"role":"user","content":"hi"}]}`, "0"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			t.Setenv("OLLAMA_GO_TEMPLATE", tt.goTemplate)

			released := make(chan struct{})
			mock := mockRunner{
				CompletionFn: func(ctx context.Context, _ llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
					defer close(released)
					<-ctx.Done()
					fn(llm.CompletionResponse{Content: "late"})
					fn(llm.CompletionResponse{Done: true})
					return ctx.Err()
				},
				ChatFn: func(ctx context.Context, _ llm.ChatRequest, fn func(llm.ChatResponse)) error {
					defer close(released)
					<-ctx.Done()
					fn(llm.ChatResponse{Message: api.Message{Content: "late"}})
					fn(llm.ChatResponse{Done: true})
					return ctx.Err()
				},
			}
			s := newServerWithMockRunner(t, &mock)
			createMinimalGGUFModel(t, s, "test", gguftest.KV{
				"tokenizer.chat_template": "{{ messages[0]['content'] }}",
			}, "{{ .Prompt }}", nil)

			disconnect := serveDisconnected(t, func(c *gin.Context) { tt.handler(s, c) }, tt.body)
			disconnect()

			select {
			case <-released:
			case <-time.After(10 * time.Second):
				t.Fatal("runner is still busy after its client disconnected")
			}
		})
	}
}

// A transfer must not block once nothing reads its progress, and must keep the
// context of its own request, not of the one that gin serves next.
func TestStreamDisconnectTransferContext(t *testing.T) {
	gin.SetMode(gin.TestMode)

	for _, tt := range []struct {
		name    string
		handler func(*Server, *gin.Context)
		body    string
	}{
		{"pull", (*Server).PullHandler, `{"model":"example.com/library/remote"}`},
		{"push", (*Server).PushHandler, `{"model":"example.com/library/local"}`},
		{"create", (*Server).CreateHandler, `{"model":"new","from":"example.com/library/remote"}`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())

			own := make(chan bool, 1)
			prev := testMakeRequestDialContext
			testMakeRequestDialContext = func(ctx context.Context, _, _ string) (net.Conn, error) {
				select {
				case own <- ctx.Value(clientKey{}) != nil:
				default:
				}
				return nil, errors.New("no registry")
			}
			t.Cleanup(func() { testMakeRequestDialContext = prev })

			var s Server
			createMinimalGGUFModel(t, &s, "example.com/library/local", nil, "", nil)
			defer serveDisconnected(t, func(c *gin.Context) { tt.handler(&s, c) }, tt.body)()

			select {
			case ok := <-own:
				if !ok {
					t.Fatal("transfer uses the context of another request")
				}
			case <-time.After(10 * time.Second):
				t.Fatal("transfer is blocked after its client disconnected")
			}
		})
	}
}
