//go:build windows || darwin

package updater

import (
	"context"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func response(status int, data string) *http.Response {
	return &http.Response{
		StatusCode:    status,
		Header:        make(http.Header),
		Body:          io.NopCloser(strings.NewReader(data)),
		ContentLength: int64(len(data)),
	}
}

func TestDownloadRetries(t *testing.T) {
	for _, tt := range []struct {
		name     string
		attempts int
		success  bool
	}{
		{"connect", 2, true},
		{"permanent", 1, false},
		{"503", 2, true},
		{"interrupted", 1, false},
		{"partial stall", 1, false},
		{"empty", 2, false},
		{"404", 1, false},
		{"verify", 1, false},
		{"headers", 2, false},
		{"body", 2, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			setupUpdateTest(t)
			synctest.Test(t, func(t *testing.T) {
				var attempts, verified int
				VerifyDownload = func(string) error {
					verified++
					if tt.name == "verify" {
						return errors.New("rejected")
					}
					return nil
				}
				tr := roundTripFunc(func(req *http.Request) (*http.Response, error) {
					if req.Method == http.MethodHead {
						attempts++
						if tt.name == "connect" && attempts == 1 {
							return nil, io.ErrClosedPipe
						}
						if tt.name == "permanent" {
							return nil, errors.New("unsupported protocol")
						}
						if tt.name == "headers" {
							<-req.Context().Done()
							return nil, req.Context().Err()
						}
						return response(200, ""), nil
					}
					switch tt.name {
					case "503":
						if attempts == 1 {
							return response(503, ""), nil
						}
					case "interrupted":
						resp := response(200, "part")
						resp.ContentLength = 10
						return resp, nil
					case "partial stall":
						resp := response(200, "")
						resp.Body = io.NopCloser(io.MultiReader(strings.NewReader("part"), stalledBody(req.Context().Done())))
						return resp, nil
					case "404":
						return response(404, ""), nil
					case "empty":
						return response(200, ""), nil
					case "body":
						resp := response(200, "")
						resp.Body = io.NopCloser(stalledBody(req.Context().Done()))
						return resp, nil
					}
					return response(200, "full"), nil
				})
				u := &Updater{client: &http.Client{Transport: tr}}
				err := u.DownloadNewRelease(t.Context(), UpdateResponse{UpdateURL: "https://example.invalid/file"})
				if (err == nil) != tt.success || attempts != tt.attempts || IsUpdatePending() != tt.success {
					t.Fatalf("attempts = %d, downloaded = %v, err = %v", attempts, IsUpdatePending(), err)
				}
				if (tt.name == "body" || tt.name == "partial stall" || tt.name == "headers") && !errors.Is(err, context.DeadlineExceeded) {
					t.Fatalf("want timeout, got %v", err)
				}
				if (verified == 1) != (tt.success || tt.name == "verify") {
					t.Errorf("verification count = %d", verified)
				}
				files, err := filepath.Glob(filepath.Join(UpdateStageDir, "*", "*"))
				if err != nil || len(files) > 1 || (len(files) == 1) != tt.success {
					t.Fatalf("files = %v, err = %v", files, err)
				}
			})
		})
	}
}

func TestDownloadRetryAfter(t *testing.T) {
	for _, tc := range []struct {
		method string
		status int
	}{
		{http.MethodHead, http.StatusTooManyRequests},
		{http.MethodGet, http.StatusServiceUnavailable},
	} {
		t.Run(tc.method, func(t *testing.T) {
			setupUpdateTest(t)
			synctest.Test(t, func(t *testing.T) {
				VerifyDownload = func(string) error { return nil }
				start := time.Now()
				var calls int
				u := &Updater{client: &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
					calls++
					if req.Method == tc.method && time.Since(start) < 2*time.Hour {
						resp := response(tc.status, "")
						delay := "7200"
						if tc.method == http.MethodGet {
							delay = start.Add(2 * time.Hour).UTC().Format(http.TimeFormat)
						}
						resp.Header.Set("Retry-After", delay)
						return resp, nil
					}
					return response(200, "full"), nil
				})}}
				download := func() error {
					return u.DownloadNewRelease(t.Context(), UpdateResponse{UpdateURL: "https://example.invalid/file"})
				}
				if err := download(); err == nil || time.Since(start) != 0 {
					t.Fatalf("expected immediate deferral, got %v after %v", err, time.Since(start))
				}
				before := calls
				<-time.After(time.Hour)
				if err := download(); err == nil || calls != before {
					t.Fatalf("retried during Retry-After: %v, calls = %d", err, calls)
				}
				<-time.After(time.Hour)
				if err := download(); err != nil || calls != before+2 {
					t.Fatalf("retry after delay: %v, calls = %d", err, calls)
				}
			})
		})
	}
}

func TestRetryAfterCappedAndTrimmed(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		start := time.Now()
		for _, header := range []string{
			" 999999999 ",
			" " + start.Add(30*24*time.Hour).UTC().Format(http.TimeFormat) + " ",
		} {
			got := retryAfter(header)
			if want := start.Add(maxRetryAfter); !got.Equal(want) {
				t.Fatalf("retryAfter(%q) = %v, want %v", header, got, want)
			}
		}
	})
}

type slowFinalRead struct {
	data string
	done bool
}

func (r *slowFinalRead) Read(p []byte) (int, error) {
	if r.done {
		return 0, io.EOF
	}
	r.done = true
	time.Sleep(downloadIdleTimeout + time.Second)
	return copy(p, r.data), io.EOF
}

func TestCompletedTransferIgnoresLateIdleTimeout(t *testing.T) {
	setupUpdateTest(t)
	synctest.Test(t, func(t *testing.T) {
		VerifyDownload = func(string) error { return nil }
		u := &Updater{client: &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			if req.Method == http.MethodHead {
				return response(200, ""), nil
			}
			resp := response(200, "")
			resp.ContentLength = 4
			resp.Body = io.NopCloser(&slowFinalRead{data: "full"})
			return resp, nil
		})}}
		if err := u.DownloadNewRelease(t.Context(), UpdateResponse{UpdateURL: "https://example.invalid/file"}); err != nil {
			t.Fatalf("completed transfer failed after late idle timer: %v", err)
		}
	})
}

type stalledBody <-chan struct{}

func (b stalledBody) Read([]byte) (int, error) {
	<-b
	return 0, context.Canceled
}

func TestCancelDuringBackoff(t *testing.T) {
	setupUpdateTest(t)
	synctest.Test(t, func(t *testing.T) {
		attempts := 0
		tr := roundTripFunc(func(req *http.Request) (*http.Response, error) {
			attempts++
			return response(503, ""), nil
		})
		u := &Updater{client: &http.Client{Transport: tr}}
		done := make(chan error, 1)
		go func() {
			done <- u.DownloadNewRelease(t.Context(), UpdateResponse{UpdateURL: "https://example.invalid/file"})
		}()
		synctest.Wait()
		u.CancelOngoingDownload()
		if err := <-done; !errors.Is(err, context.Canceled) || attempts != 1 {
			t.Fatalf("err = %v, attempts = %d", err, attempts)
		}
	})
}

func TestLongDownloadKeepsChecking(t *testing.T) {
	setupUpdateTest(t)
	VerifyDownload = func(string) error { return nil }
	UpdateCheckInterval = time.Hour
	UpdateCheckURLBase = "https://example.invalid/api/update"
	synctest.Test(t, func(t *testing.T) {
		var checks atomic.Int32
		tr := roundTripFunc(func(req *http.Request) (*http.Response, error) {
			if req.URL.Path == "/api/update" {
				checks.Add(1)
				return response(204, ""), nil
			}
			if req.Method == http.MethodHead {
				return response(200, ""), nil
			}
			resp := response(200, "")
			resp.ContentLength = 361
			reader, writer := io.Pipe()
			resp.Body = reader
			go func() {
				defer writer.Close()
				// A slow transfer can run past six hours without stalling.
				for range 361 {
					<-time.After(time.Minute)
					if _, err := io.WriteString(writer, "a"); err != nil {
						return
					}
				}
			}()
			return resp, nil
		})
		u := &Updater{client: &http.Client{Transport: tr}}
		err := u.DownloadNewRelease(t.Context(), UpdateResponse{UpdateURL: "https://example.invalid/file"})
		if err != nil || checks.Load() != 6 {
			t.Fatalf("err = %v, checks = %d", err, checks.Load())
		}
		if _, err := os.Stat(mustPending(t).path()); err != nil {
			t.Fatal(err)
		}
	})
}
