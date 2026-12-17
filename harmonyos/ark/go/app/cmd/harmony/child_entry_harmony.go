//go:build harmonyos && harmony_ark

package main

import "C"

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	core "github.com/ollama/ollama/app/server"
	"github.com/ollama/ollama/envconfig"
	child "github.com/ollama/ollama/internal/harmonychild"
	"golang.org/x/sys/unix"
)

var owner *os.File

//export HarmonyDesktop
func HarmonyDesktop(dir, ca, session *C.char, port, ctrl, lease C.int) {
	child.Init(int(ctrl))
	owner = child.OpenChannel(int(lease))
	home := C.GoString(dir)
	child.Setup(home, C.GoString(ca), int(port))
	os.Setenv("PICO_HAP_SESSION", C.GoString(session))
	uiPort := 11435
	if port == 11435 {
		uiPort = 11437
	}
	os.Args = []string{"ollama-app", "--listen", "127.0.0.1:" + strconv.Itoa(uiPort), "--data", filepath.Join(home, "desktop")}
	main()
}

func harmonyRuntimeLayout(_ string) (harmonyRuntimePaths, error) {
	lib := child.Root
	components := map[string]string{
		"ollama-app":            lib + "/libollama_app.so",
		"ollama":                lib + "/libollama_core.so",
		"ollama-qwen4-x90":      lib + "/libollama_x90_short.so",
		"ollama-qwen4-x90-long": lib + "/libollama_x90_long.so",
	}
	return harmonyRuntimePaths{BinRoot: lib, Components: components}, nil
}
func harmonySelfShutdownIdentity(_ string) (serverIdentity, error) {
	t, e := child.Ticks(os.Getpid())
	return serverIdentity{PID: os.Getpid(), UID: os.Getuid(), StartTicks: t, Executable: child.Root + "/libollama_app.so"}, e
}
func harmonyAppContext(parent context.Context) (context.Context, context.CancelFunc) {
	return watchParentLifeline(parent, owner, func(err error) {
		if err == nil {
			parentLeaseLost.Store(true)
		}
	})
}

type arkService struct {
	mu       sync.Mutex
	process  *child.Process
	identity core.CoreIdentity
	bound    string
}

func (s *arkService) run(ctx context.Context, c *harmonyCore) error {
	settings, err := c.database.Settings()
	if err != nil {
		return err
	}
	root, err := c.selectedModelRoot()
	if err != nil {
		return err
	}
	disabled, err := c.database.CloudDisabled()
	if err != nil {
		return err
	}
	bind, endpoint, err := c.endpoint()
	if err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	proc, err := child.Launch('c')
	if err != nil {
		return err
	}
	defer func() {
		_ = proc.CloseWrite()
		proc.Channel.Close()
		proc.Wait()
		s.mu.Lock()
		s.process = nil
		s.mu.Unlock()
	}()
	boot := child.CoreOptions{Models: root, Bind: bind, Browser: settings.Browser, Context: strconv.Itoa(int(settings.ContextLength)), NoCloud: disabled}
	conn := proc.Channel
	if err = conn.SetDeadline(time.Now().Add(12 * time.Second)); err != nil {
		return err
	}
	if err = json.NewEncoder(conn).Encode(boot); err != nil {
		return err
	}
	var ack child.Bind
	if err = json.NewDecoder(io.LimitReader(conn, 8192)).Decode(&ack); err != nil {
		return fmt.Errorf("core startup: %w", err)
	}
	if ack.PID != proc.PID || ack.Address != bind || proc.Exited() {
		return errors.New("core listen acknowledgement mismatch")
	}
	ticks, err := strconv.ParseUint(proc.Start, 10, 64)
	if err != nil {
		return err
	}
	id := core.CoreIdentity{PID: proc.PID, StartTicks: ticks, UID: uint32(os.Getuid()), Executable: c.executable}
	if err = conn.SetDeadline(time.Time{}); err != nil {
		return err
	}
	s.mu.Lock()
	s.process, s.identity, s.bound = proc, id, endpoint.Host
	s.mu.Unlock()
	done := make(chan error, 1)
	go func() {
		var one [1]byte
		_, err := conn.Read(one[:])
		done <- err
	}()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case err := <-done:
		return fmt.Errorf("core disconnected: %w", err)
	}
}
func (s *arkService) observe(_ string) (core.CoreIdentity, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.process == nil || s.process.Exited() {
		return core.CoreIdentity{}, os.ErrNotExist
	}
	return s.identity, nil
}
func (s *arkService) proof(id core.CoreIdentity, bind string) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.process != nil && s.identity == id && bind == s.bound && !s.process.Exited() {
		return "ark-private-channel-bind"
	}
	return ""
}
func (s *arkService) ready(ctx context.Context, id core.CoreIdentity, endpoint *url.URL) bool {
	if s.proof(id, endpoint.Host) == "" {
		return false
	}
	u := *endpoint
	u.Path = "/api/version"
	req, err := http.NewRequestWithContext(ctx, "GET", u.String(), nil)
	if err != nil {
		return false
	}
	tr := &http.Transport{Proxy: nil, DisableKeepAlives: true}
	defer tr.CloseIdleConnections()
	client := http.Client{Transport: tr, Timeout: 500 * time.Millisecond, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	resp, err := client.Do(req)
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == 200 && s.proof(id, endpoint.Host) != ""
}
func configureHarmonyCore(c *harmonyCore) *harmonyCore {
	s := &arkService{}
	c.executable = child.Root + "/libollama_core.so"
	c.observe = s.observe
	c.ready = s.ready
	c.proof = s.proof
	c.run = func(ctx context.Context) error { return s.run(ctx, c) }
	return c
}

// Keep history and the service controls accessible even if another application
// has taken the loopback port. Never proxy a model request to that listener.
func arkNeedsCore(r *http.Request) bool {
	switch r.URL.Path {
	case "/api/tags", "/api/ps", "/api/show", "/api/status", "/api/version",
		"/api/experimental/model-recommendations", "/api/harmony/downloads",
		"/api/generate", "/api/chat", "/api/pull", "/api/delete",
		"/api/v1/models/pull", "/api/v1/model/upstream", "/api/v1/inference-compute",
		"/api/me", "/api/signout":
		return true
	}
	return r.Method == http.MethodPost && strings.HasPrefix(r.URL.Path, "/api/v1/chat/")
}

func (c *harmonyCore) arkLocalAPI(snap coreSnapshot) string {
	if snap.State != "ready" || snap.ReadinessProof != "ark-private-channel-bind+http" {
		return ""
	}
	endpoint := envconfig.ConnectableHost()
	id, err := c.observe(c.executable)
	if err != nil || id.PID != snap.PID || id.StartTicks != snap.StartTicks ||
		c.proof(id, endpoint.Host) != "ark-private-channel-bind" {
		return ""
	}
	return endpoint.String()
}

func (c *harmonyCore) guardArkRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if arkNeedsCore(r) && c.arkLocalAPI(c.Snapshot()) == "" {
			http.Error(w, "Ollama is not ready. Check Settings → Inference service, then refresh Models.", http.StatusServiceUnavailable)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// The local installer has no public HNP or standalone llama-server.
// Never adopt or launch an executable from an earlier installation.
type noStandaloneServer struct{}

func (noStandaloneServer) Start(context.Context, serverConfig) error {
	return errors.New("standalone llama-server is unavailable in the X90 local installer")
}
func (noStandaloneServer) Stop() error { return nil }

func configureHarmonyServer(s *harmonyServer) {
	s.backend = noStandaloneServer{}
}

func harmonyManagedInspect(ctx context.Context, root, name string) (harmonyModelFile, bool, error) {
	if root == os.Getenv("OLLAMA_MODELS") {
		if err := ctx.Err(); err != nil {
			return harmonyModelFile{}, true, err
		}
		m, err := harmonyInspectModel(name)
		return m, true, err
	}
	return harmonyModelFile{}, true, errors.New("external model inspection requires a separate storage worker")
}
func harmonyManagedStorageProbe(context.Context, int, unix.Stat_t, string) (*storageNativeResult, string, bool, error) {
	return nil, "", true, errors.New("native storage probe unavailable")
}
