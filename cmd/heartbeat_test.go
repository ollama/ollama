package cmd

import (
	"bufio"
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/spf13/cobra"
)

func startDroppingTCPServer(t *testing.T, writeBeforeClose string, reset bool) string {
	t.Helper()

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	t.Cleanup(func() {
		http.DefaultClient.CloseIdleConnections()
		_ = ln.Close()
		<-done
	})

	go func() {
		defer close(done)
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			_ = conn.SetDeadline(time.Now().Add(2 * time.Second))
			r := bufio.NewReader(conn)
			for {
				line, err := r.ReadString('\n')
				if err != nil || line == "\r\n" || line == "\n" {
					break
				}
			}
			if writeBeforeClose != "" {
				_, _ = conn.Write([]byte(writeBeforeClose))
			}
			if reset {
				if tc, ok := conn.(*net.TCPConn); ok {
					if err := tc.SetLinger(0); err != nil {
						t.Errorf("SetLinger(0): %v", err)
					}
				}
			}
			_ = conn.Close()
		}
	}()

	return "http://" + ln.Addr().String()
}

func TestCheckServerHeartbeatDroppedConnection(t *testing.T) {
	tests := []struct {
		name             string
		writeBeforeClose string
		reset            bool
		wantErr          error
		args             []string
	}{
		{
			name:    "launch immediate EOF",
			wantErr: io.EOF,
			args:    []string{"launch", "claude"},
		},
		{
			name:             "launch partial HTTP header unexpected EOF",
			writeBeforeClose: "HTTP/1.1 200",
			wantErr:          io.ErrUnexpectedEOF,
			args:             []string{"launch", "opencode"},
		},
		{
			name:  "launch TCP reset",
			reset: true,
			args:  []string{"launch", "claude"},
		},
		{
			name:    "list immediate EOF",
			wantErr: io.EOF,
			args:    []string{"list"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			host := startDroppingTCPServer(t, tt.writeBeforeClose, tt.reset)
			t.Setenv("OLLAMA_HOST", host)

			root := NewCLI()
			root.SilenceUsage = true
			root.SilenceErrors = true
			root.SetArgs(tt.args)

			err := root.ExecuteContext(t.Context())
			if err == nil {
				t.Fatal("ExecuteContext() = nil, want connection error")
			}
			if tt.wantErr != nil && !errors.Is(err, tt.wantErr) {
				t.Errorf("error = %v, want errors.Is(_, %v)", err, tt.wantErr)
			}
			if tt.reset {
				var opErr *net.OpError
				if !errors.As(err, &opErr) || errors.Is(err, io.EOF) {
					t.Errorf("error = %v, want *net.OpError TCP reset (not EOF)", err)
				}
			}
			msg := err.Error()
			for _, want := range []string{"could not connect", host, "Ollama is running", "OLLAMA_HOST"} {
				if !strings.Contains(msg, want) {
					t.Errorf("error %q missing %q", msg, want)
				}
			}
			if strings.Contains(msg, `Head "`) {
				t.Errorf("error %q still exposes raw Head URL error", msg)
			}
		})
	}
}

func TestCheckServerHeartbeatPreservesNonConnectionErrors(t *testing.T) {
	t.Run("HTTP 503 status error", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, "service unavailable", http.StatusServiceUnavailable)
		}))
		t.Cleanup(srv.Close)
		t.Cleanup(http.DefaultClient.CloseIdleConnections)
		t.Setenv("OLLAMA_HOST", srv.URL)

		cmd := &cobra.Command{}
		cmd.SetContext(t.Context())

		err := checkServerHeartbeat(cmd, nil)
		var statusErr api.StatusError
		if !errors.As(err, &statusErr) || statusErr.StatusCode != http.StatusServiceUnavailable {
			t.Fatalf("error = %v, want StatusError 503", err)
		}
	})

	t.Run("HTTP 401 authorization error", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusUnauthorized)
		}))
		t.Cleanup(srv.Close)
		t.Cleanup(http.DefaultClient.CloseIdleConnections)
		t.Setenv("OLLAMA_HOST", srv.URL)

		cmd := &cobra.Command{}
		cmd.SetContext(t.Context())

		err := checkServerHeartbeat(cmd, nil)
		var authErr api.AuthorizationError
		if !errors.As(err, &authErr) || authErr.StatusCode != http.StatusUnauthorized {
			t.Fatalf("error = %v, want AuthorizationError 401", err)
		}
	})

	t.Run("canceled context", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
		}))
		t.Cleanup(srv.Close)
		t.Cleanup(http.DefaultClient.CloseIdleConnections)
		t.Setenv("OLLAMA_HOST", srv.URL)

		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		cmd := &cobra.Command{}
		cmd.SetContext(ctx)

		err := checkServerHeartbeat(cmd, nil)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("error = %v, want context.Canceled", err)
		}
		if strings.Contains(err.Error(), "OLLAMA_HOST") {
			t.Fatalf("canceled context should not be rewritten as connection error: %v", err)
		}
	})

	t.Run("TLS client-certificate alert", func(t *testing.T) {
		srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
		}))
		srv.TLS = &tls.Config{
			ClientAuth: tls.RequireAndVerifyClientCert,
			MaxVersion: tls.VersionTLS12,
		}
		srv.Config.ErrorLog = log.New(io.Discard, "", 0)
		srv.StartTLS()
		t.Cleanup(srv.Close)
		t.Cleanup(srv.Client().CloseIdleConnections)
		t.Setenv("OLLAMA_HOST", srv.URL)

		u, err := url.Parse(srv.URL)
		if err != nil {
			t.Fatal(err)
		}
		hbErr := api.NewClient(u, srv.Client()).Heartbeat(t.Context())
		if hbErr == nil {
			t.Fatal("Heartbeat() = nil, want TLS alert error")
		}
		var opErr *net.OpError
		if !errors.As(hbErr, &opErr) || opErr.Op != "remote error" {
			t.Fatalf("Heartbeat() = %v, want *net.OpError with Op \"remote error\"", hbErr)
		}
		if got := formatHeartbeatError(hbErr); got != hbErr {
			t.Fatalf("TLS alert error was rewritten: got %v, want unchanged %v", got, hbErr)
		}
	})

	t.Run("x509 unknown authority", func(t *testing.T) {
		tlsErr := &url.Error{
			Op:  "Head",
			URL: "https://example.com/",
			Err: x509.UnknownAuthorityError{},
		}
		if got := formatHeartbeatError(tlsErr); got != tlsErr {
			t.Fatalf("TLS error = %v, want unchanged %v", got, tlsErr)
		}
	})

	t.Run("healthy server", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
		}))
		t.Cleanup(srv.Close)
		t.Cleanup(http.DefaultClient.CloseIdleConnections)
		t.Setenv("OLLAMA_HOST", srv.URL)

		cmd := &cobra.Command{}
		cmd.SetContext(t.Context())

		if err := checkServerHeartbeat(cmd, nil); err != nil {
			t.Fatalf("checkServerHeartbeat() = %v, want nil", err)
		}
	})
}
