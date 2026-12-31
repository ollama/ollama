package server

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/auth"
	"github.com/ollama/ollama/transfer"
)

type registryChallenge struct {
	Realm   string
	Service string
	Scope   string
}

func (r registryChallenge) URL() (*url.URL, error) {
	redirectURL, err := url.Parse(r.Realm)
	if err != nil {
		return nil, err
	}

	values := redirectURL.Query()
	values.Add("service", r.Service)
	for _, s := range strings.Split(r.Scope, " ") {
		values.Add("scope", s)
	}

	values.Add("ts", strconv.FormatInt(time.Now().Unix(), 10))

	nonce, err := auth.NewNonce(rand.Reader, 16)
	if err != nil {
		return nil, err
	}

	values.Add("nonce", nonce)

	redirectURL.RawQuery = values.Encode()
	return redirectURL, nil
}

func getAuthorizationToken(ctx context.Context, challenge registryChallenge, original *url.URL) (string, error) {
	redirectURL, err := challenge.URL()
	if err != nil {
		return "", fmt.Errorf("%w: %w", transfer.ErrAuth, err)
	}

	// Validate that the realm host matches the original request host and does
	// not downgrade https to plain http before sending signed credentials.
	if original == nil || redirectURL.Host != original.Host {
		var origHost string
		if original != nil {
			origHost = original.Host
		}
		return "", fmt.Errorf("%w: realm host %q does not match original host %q", transfer.ErrAuth, redirectURL.Host, origHost)
	}
	if err := transfer.ValidateRedirectScheme(redirectURL, original.String()); err != nil {
		return "", fmt.Errorf("%w: %w", transfer.ErrAuth, err)
	}

	sha256sum := sha256.Sum256(nil)
	data := []byte(fmt.Sprintf("%s,%s,%s", http.MethodGet, redirectURL.String(), base64.StdEncoding.EncodeToString([]byte(hex.EncodeToString(sha256sum[:])))))

	headers := make(http.Header)
	signature, err := auth.Sign(ctx, data)
	if err != nil {
		return "", err
	}

	headers.Add("Authorization", signature)

	response, err := makeRequest(ctx, http.MethodGet, redirectURL, headers, nil, &registryOptions{})
	if err != nil {
		return "", err
	}
	defer response.Body.Close()

	body, err := io.ReadAll(io.LimitReader(response.Body, 1<<20))
	if err != nil {
		return "", fmt.Errorf("%d: %v", response.StatusCode, err)
	}

	if response.StatusCode >= http.StatusBadRequest {
		var msg error
		if len(body) > 0 {
			msg = fmt.Errorf("%d: %s", response.StatusCode, body)
		} else {
			msg = fmt.Errorf("%d", response.StatusCode)
		}
		if response.StatusCode < http.StatusInternalServerError &&
			response.StatusCode != http.StatusRequestTimeout &&
			response.StatusCode != http.StatusTooManyRequests {
			return "", fmt.Errorf("%w: %w", transfer.ErrAuth, msg)
		}
		return "", msg
	}

	var token api.TokenResponse
	if err := json.Unmarshal(body, &token); err != nil {
		return "", err
	}

	return token.Token, nil
}
