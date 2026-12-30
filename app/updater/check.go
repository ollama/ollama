//go:build windows || darwin

package updater

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"path"
	"runtime"
	"strconv"
	"time"

	"github.com/ollama/ollama/auth"
)

// Check sends the desktop heartbeat even when automatic updates are disabled.
// A nil release and nil error means the server did not offer an update.
func (u *Updater) Check(ctx context.Context) (*Release, error) {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()

	endpoint, err := url.Parse(u.checkURL)
	if err != nil {
		return nil, err
	}
	query := endpoint.Query()
	query.Set("os", runtime.GOOS)
	query.Set("arch", runtime.GOARCH)
	query.Set("version", u.version)
	preview := u.preferences().PreviewUpdates
	if preview {
		query.Set("channel", "preview")
	} else {
		query.Set("channel", "stable")
	}
	query.Set("ts", strconv.FormatInt(time.Now().Unix(), 10))
	if runtime.GOOS == "darwin" && u.store != nil {
		if id, err := u.store.ID(); err == nil && id != "" {
			query.Set("id", id)
		}
	}
	nonce, err := auth.NewNonce(rand.Reader, 16)
	if err != nil {
		return nil, err
	}
	query.Set("nonce", nonce)
	endpoint.RawQuery = query.Encode()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint.String(), nil)
	if err != nil {
		return nil, err
	}

	// Preserve the unsigned first check before the server has created a key.
	sig, err := u.sign(ctx, []byte(req.Method+","+req.URL.RequestURI()))
	if err != nil {
		slog.Debug("unable to sign update check", "error", err)
	} else if sig != "" {
		req.Header.Set("Authorization", sig)
	}
	req.Header.Set("User-Agent", fmt.Sprintf("ollama/%s %s Go/%s %s", u.version, runtime.GOARCH, runtime.Version(), UserAgentOS()))

	resp, err := u.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusNoContent:
		return nil, nil
	case http.StatusOK:
	default:
		return nil, fmt.Errorf("update check returned HTTP %d", resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return nil, err
	}
	var r Release
	if err := json.Unmarshal(body, &r); err != nil {
		return nil, err
	}
	artifact, err := url.Parse(r.URL)
	if err != nil || artifact.Host == "" || (artifact.Scheme != "https" && artifact.Scheme != "http") {
		return nil, fmt.Errorf("invalid update URL %q", r.URL)
	}
	// Older responses only have the tag in the release URL.
	if r.Version == "" {
		r.Version = path.Base(path.Dir(artifact.Path))
	}
	r.Preview = preview
	return &r, nil
}
