package server

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/klauspost/compress/zstd"

	"github.com/ollama/ollama/auth"
	"github.com/ollama/ollama/envconfig"
	internalcloud "github.com/ollama/ollama/internal/cloud"
	"github.com/ollama/ollama/openai"
	"github.com/ollama/ollama/version"
)

const (
	defaultCloudProxyBaseURL       = "https://ollama.com:443"
	defaultCloudProxySigningHost   = "ollama.com"
	cloudProxyBaseURLEnv           = "OLLAMA_CLOUD_BASE_URL"
	cloudProxyCopyErrorKey         = "cloud_proxy_copy_error"
	cloudWebSearchOrchestrationKey = "cloud_web_search_orchestration"
	cloudProxyClientVersionHeader  = "X-Ollama-Client-Version"

	// maxDecompressedBodySize limits the size of a decompressed request body
	maxDecompressedBodySize = 20 << 20
	maxCloudErrorBodySize   = 64 << 10
)

var (
	cloudProxyBaseURL     = defaultCloudProxyBaseURL
	cloudProxySigningHost = defaultCloudProxySigningHost
	cloudProxySignRequest = signCloudProxyRequest
	cloudProxySigninURL   = signinURL
)

var hopByHopHeaders = map[string]struct{}{
	"connection":          {},
	"content-length":      {},
	"proxy-connection":    {},
	"keep-alive":          {},
	"proxy-authenticate":  {},
	"proxy-authorization": {},
	"te":                  {},
	"trailer":             {},
	"transfer-encoding":   {},
	"upgrade":             {},
}

func init() {
	baseURL, signingHost, overridden, err := resolveCloudProxyBaseURL(envconfig.Var(cloudProxyBaseURLEnv), mode)
	if err != nil {
		slog.Warn("ignoring cloud base URL override", "env", cloudProxyBaseURLEnv, "error", err)
		return
	}

	cloudProxyBaseURL = baseURL
	cloudProxySigningHost = signingHost

	if overridden {
		slog.Info("cloud base URL override enabled", "env", cloudProxyBaseURLEnv, "url", cloudProxyBaseURL, "mode", mode)
	}
}

func cloudPassthroughMiddleware(disabledOperation string) gin.HandlerFunc {
	return func(c *gin.Context) {
		if c.Request.Method != http.MethodPost {
			c.Next()
			return
		}

		// Decompress zstd-encoded request bodies so we can inspect the model
		if c.GetHeader("Content-Encoding") == "zstd" {
			reader, err := zstd.NewReader(c.Request.Body, zstd.WithDecoderMaxMemory(8<<20))
			if err != nil {
				c.JSON(http.StatusBadRequest, gin.H{"error": "failed to decompress request body"})
				c.Abort()
				return
			}
			defer reader.Close()
			c.Request.Body = http.MaxBytesReader(c.Writer, io.NopCloser(reader), maxDecompressedBodySize)
			c.Request.Header.Del("Content-Encoding")
		}

		// TODO(drifkin): Avoid full-body buffering here for model detection.
		// A future optimization can parse just enough JSON to read "model" (and
		// optionally short-circuit cloud-disabled explicit-cloud requests) while
		// preserving raw passthrough semantics.
		body, err := readRequestBody(c.Request)
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			c.Abort()
			return
		}

		model, ok := extractModelField(body)
		if !ok {
			c.Next()
			return
		}

		modelRef, err := parseAndValidateModelRef(model)
		if err != nil || modelRef.Source != modelSourceCloud {
			c.Next()
			return
		}

		normalizedBody, err := replaceJSONModelField(body, modelRef.Base)
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			c.Abort()
			return
		}

		// Keep server-side web search on the local compatibility middleware path.
		// The converted model requests use Ollama's /api/chat contract, including
		// for cloud models; all other cloud compatibility traffic remains raw
		// passthrough.
		if hasWebSearchTool(c.Request.URL.Path, body) {
			c.Set(cloudWebSearchOrchestrationKey, true)
			c.Next()
			return
		}

		proxyCloudRequest(c, normalizedBody, disabledOperation)
		c.Abort()
	}
}

func cloudModelPathPassthroughMiddleware(disabledOperation string) gin.HandlerFunc {
	return func(c *gin.Context) {
		modelName := strings.TrimSpace(c.Param("model"))
		if modelName == "" {
			c.Next()
			return
		}

		modelRef, err := parseAndValidateModelRef(modelName)
		if err != nil || modelRef.Source != modelSourceCloud {
			c.Next()
			return
		}

		proxyPath := "/v1/models/" + modelRef.Base
		proxyCloudRequestWithPath(c, nil, proxyPath, disabledOperation)
		c.Abort()
	}
}

func proxyCloudJSONRequest(c *gin.Context, payload any, disabledOperation string) {
	// TEMP(drifkin): we currently split out this `WithPath` method because we are
	// mapping `/v1/messages` + web_search to `/api/chat` temporarily. Once we
	// stop doing this, we can inline this method.
	proxyCloudJSONRequestWithPath(c, payload, c.Request.URL.Path, disabledOperation)
}

func proxyCloudJSONRequestWithPath(c *gin.Context, payload any, path string, disabledOperation string) {
	body, err := marshalNoHTMLEscape(payload)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	proxyCloudRequestWithPath(c, body, path, disabledOperation)
}

func proxyCloudRequest(c *gin.Context, body []byte, disabledOperation string) {
	proxyCloudRequestWithPath(c, body, c.Request.URL.Path, disabledOperation)
}

func proxyCloudRequestWithPath(c *gin.Context, body []byte, path string, disabledOperation string) {
	if disabled, _ := internalcloud.Status(); disabled {
		c.JSON(http.StatusForbidden, gin.H{"error": internalcloud.DisabledError(disabledOperation)})
		return
	}

	baseURL, err := url.Parse(cloudProxyBaseURL)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	targetURL := baseURL.ResolveReference(&url.URL{
		Path:     path,
		RawQuery: c.Request.URL.RawQuery,
	})

	outReq, err := http.NewRequestWithContext(c.Request.Context(), c.Request.Method, targetURL.String(), bytes.NewReader(body))
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	copyProxyRequestHeaders(outReq.Header, c.Request.Header)
	transformChat := path == "/api/chat" && c.GetBool(cloudWebSearchOrchestrationKey)
	if transformChat {
		// Let net/http negotiate and decode gzip. Client encodings describe the
		// downstream representation, not the JSON that compatibility writers read.
		outReq.Header.Del("Accept-Encoding")
	}
	if clientVersion := strings.TrimSpace(version.Version); clientVersion != "" {
		outReq.Header.Set(cloudProxyClientVersionHeader, clientVersion)
	}
	if outReq.Header.Get("Content-Type") == "" && len(body) > 0 {
		outReq.Header.Set("Content-Type", "application/json")
	}

	if err := cloudProxySignRequest(outReq.Context(), outReq); err != nil {
		slog.Warn("cloud proxy signing failed", "error", err)
		writeCloudUnauthorized(c, path)
		return
	}

	// TODO(drifkin): Add phase-specific proxy timeouts.
	// Connect/TLS/TTFB should have bounded timeouts, but once streaming starts
	// we should not enforce a short total timeout for long-lived responses.
	resp, err := http.DefaultClient.Do(outReq)
	if err != nil {
		c.JSON(http.StatusBadGateway, gin.H{"error": err.Error()})
		return
	}
	defer resp.Body.Close()

	if transformChat {
		// The compatibility writer owns the downstream representation headers.
		resp.Header.Del("Content-Type")
		resp.Header.Del("Content-Length")
	}
	copyProxyResponseHeaders(c.Writer.Header(), resp.Header)
	if transformChat {
		c.Writer.Header().Del("Content-Encoding")
		if encoding := resp.Header.Get("Content-Encoding"); encoding != "" && !strings.EqualFold(encoding, "identity") {
			c.JSON(http.StatusBadGateway, gin.H{"error": "unsupported cloud response encoding: " + encoding})
			return
		}
	}
	c.Status(resp.StatusCode)

	isResponses := c.Request.URL.Path == "/v1/responses"
	if transformChat && resp.StatusCode == http.StatusOK {
		var request struct {
			Stream *bool `json:"stream"`
		}
		if err = json.Unmarshal(body, &request); err == nil {
			err = copyCloudChatResponse(c.Writer, resp.Body, request.Stream == nil || *request.Stream)
		}
		if isResponses && err != nil && openai.IsContextLengthMessage(err.Error()) {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	} else if isResponses && (resp.StatusCode == http.StatusBadRequest || resp.StatusCode == http.StatusRequestEntityTooLarge) {
		// Keep small errors together across short reads. Larger bodies still stream.
		var errorBody []byte
		if errorBody, err = io.ReadAll(io.LimitReader(resp.Body, maxCloudErrorBodySize+1)); err == nil {
			if len(errorBody) > maxCloudErrorBodySize {
				err = copyProxyResponseBody(c.Writer, io.MultiReader(bytes.NewReader(errorBody), resp.Body))
			} else if !transformChat {
				switch strings.ToLower(resp.Header.Get("Content-Encoding")) {
				case "", "identity":
					errorBody = withResponsesContextLengthCode(errorBody)
				case "gzip":
					errorBody = withGzipResponsesContextLengthCode(errorBody)
				}
				err = copyProxyResponseBody(c.Writer, bytes.NewReader(errorBody))
			} else if len(errorBody) > 0 {
				// The web-search writer decodes each Write as a complete native chat error.
				_, err = c.Writer.Write(errorBody)
			}
		}
	} else {
		err = copyProxyResponseBody(c.Writer, resp.Body)
	}
	if err != nil {
		ctxErr := c.Request.Context().Err()
		if errors.Is(err, context.Canceled) && errors.Is(ctxErr, context.Canceled) {
			slog.Debug(
				"cloud proxy response stream closed by client",
				"path", c.Request.URL.Path,
				"status", resp.StatusCode,
			)
			return
		}

		slog.Warn(
			"cloud proxy response copy failed",
			"path", c.Request.URL.Path,
			"upstream_path", path,
			"status", resp.StatusCode,
			"request_context_canceled", ctxErr != nil,
			"request_context_err", ctxErr,
			"error", err,
		)
		if ctxErr != nil {
			return
		}
		err = fmt.Errorf("failed to read cloud response: %w", err)
		if !transformChat {
			if c.Writer.Written() {
				c.Set(cloudProxyCopyErrorKey, err)
				return
			}
			// The JSON error body replaces the upstream representation.
			c.Writer.Header().Del("Content-Encoding")
			c.Header("Content-Type", "application/json")
		}
		c.JSON(http.StatusBadGateway, gin.H{"error": err.Error()})
	}
}

func abortInterruptedCloudResponse(c *gin.Context) {
	c.Next()
	if c.GetError(cloudProxyCopyErrorKey) != nil {
		panic(http.ErrAbortHandler)
	}
}

func replaceJSONModelField(body []byte, model string) ([]byte, error) {
	if len(body) == 0 {
		return body, nil
	}

	var payload map[string]json.RawMessage
	if err := json.Unmarshal(body, &payload); err != nil {
		return nil, err
	}

	modelJSON, err := json.Marshal(model)
	if err != nil {
		return nil, err
	}
	payload["model"] = modelJSON

	return marshalNoHTMLEscape(payload)
}

// marshalNoHTMLEscape is json.Marshal without HTML escaping, which would turn
// each <, >, and & in a client's values into six bytes that count against
// upstream byte limits.
func marshalNoHTMLEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

func readRequestBody(r *http.Request) ([]byte, error) {
	if r.Body == nil {
		return nil, nil
	}

	body, err := io.ReadAll(r.Body)
	if err != nil {
		return nil, err
	}

	r.Body = io.NopCloser(bytes.NewReader(body))
	return body, nil
}

func extractModelField(body []byte) (string, bool) {
	if len(body) == 0 {
		return "", false
	}

	var payload map[string]json.RawMessage
	if err := json.Unmarshal(body, &payload); err != nil {
		return "", false
	}

	raw, ok := payload["model"]
	if !ok {
		return "", false
	}

	var model string
	if err := json.Unmarshal(raw, &model); err != nil {
		return "", false
	}

	model = strings.TrimSpace(model)
	return model, model != ""
}

func hasWebSearchTool(path string, body []byte) bool {
	if len(body) == 0 {
		return false
	}

	if path == "/v1/responses" {
		var payload struct {
			Tools []openai.ResponsesTool `json:"tools"`
		}
		return json.Unmarshal(body, &payload) == nil && openai.HasWebSearchTool(payload.Tools)
	}

	if path != "/v1/messages" {
		return false
	}

	var payload struct {
		Tools []struct {
			Type string `json:"type"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		return false
	}

	for _, tool := range payload.Tools {
		if strings.HasPrefix(strings.TrimSpace(tool.Type), "web_search") {
			return true
		}
	}

	return false
}

func writeCloudUnauthorized(c *gin.Context, path string) {
	signinURL, err := cloudProxySigninURL()
	if err != nil {
		signinURL = ""
	}
	// Responses passthrough runs before the compatibility writer. Requests
	// routed through /api/chat (including web search) still need native errors.
	if path == "/v1/responses" {
		c.JSON(http.StatusUnauthorized, openai.NewResponsesAuthenticationError(signinURL))
		return
	}

	response := gin.H{"error": "unauthorized"}
	if err == nil {
		response["signin_url"] = signinURL
	}
	c.JSON(http.StatusUnauthorized, response)
}

func signCloudProxyRequest(ctx context.Context, req *http.Request) error {
	if !strings.EqualFold(req.URL.Hostname(), cloudProxySigningHost) {
		return nil
	}

	ts := strconv.FormatInt(time.Now().Unix(), 10)
	challenge := buildCloudSignatureChallenge(req, ts)
	signature, err := auth.Sign(ctx, []byte(challenge))
	if err != nil {
		return err
	}

	req.Header.Set("Authorization", signature)
	return nil
}

func buildCloudSignatureChallenge(req *http.Request, ts string) string {
	query, err := url.ParseQuery(req.URL.RawQuery)
	if err != nil {
		// Preserve malformed queries for the cloud to reject. Its verifier uses
		// the first timestamp, so prepend ours ahead of any client value.
		req.URL.RawQuery = "ts=" + ts + "&" + req.URL.RawQuery
	} else {
		query.Set("ts", ts)
		req.URL.RawQuery = query.Encode()
	}

	return fmt.Sprintf("%s,%s", req.Method, req.URL.RequestURI())
}

func resolveCloudProxyBaseURL(rawOverride string, runMode string) (baseURL string, signingHost string, overridden bool, err error) {
	baseURL = defaultCloudProxyBaseURL
	signingHost = defaultCloudProxySigningHost

	rawOverride = strings.TrimSpace(rawOverride)
	if rawOverride == "" {
		return baseURL, signingHost, false, nil
	}

	u, err := url.Parse(rawOverride)
	if err != nil {
		return "", "", false, fmt.Errorf("invalid URL: %w", err)
	}
	if u.Scheme == "" || u.Host == "" {
		return "", "", false, fmt.Errorf("invalid URL: scheme and host are required")
	}
	if u.User != nil {
		return "", "", false, fmt.Errorf("invalid URL: userinfo is not allowed")
	}
	if u.Path != "" && u.Path != "/" {
		return "", "", false, fmt.Errorf("invalid URL: path is not allowed")
	}
	if u.RawQuery != "" || u.Fragment != "" {
		return "", "", false, fmt.Errorf("invalid URL: query and fragment are not allowed")
	}

	host := u.Hostname()
	if host == "" {
		return "", "", false, fmt.Errorf("invalid URL: host is required")
	}

	loopback := isLoopbackHost(host)
	if runMode == gin.ReleaseMode && !loopback {
		return "", "", false, fmt.Errorf("non-loopback cloud override is not allowed in release mode")
	}
	if !loopback && !strings.EqualFold(u.Scheme, "https") {
		return "", "", false, fmt.Errorf("non-loopback cloud override must use https")
	}

	u.Path = ""
	u.RawPath = ""
	u.RawQuery = ""
	u.Fragment = ""

	return u.String(), strings.ToLower(host), true, nil
}

func isLoopbackHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}

	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func copyProxyRequestHeaders(dst, src http.Header) {
	connectionTokens := connectionHeaderTokens(src)
	for key, values := range src {
		if isHopByHopHeader(key) || isConnectionTokenHeader(key, connectionTokens) {
			continue
		}

		dst.Del(key)
		for _, value := range values {
			dst.Add(key, value)
		}
	}
}

func copyProxyResponseHeaders(dst, src http.Header) {
	connectionTokens := connectionHeaderTokens(src)
	for key, values := range src {
		if isHopByHopHeader(key) || isConnectionTokenHeader(key, connectionTokens) {
			continue
		}

		dst.Del(key)
		for _, value := range values {
			dst.Add(key, value)
		}
	}
}

func withResponsesContextLengthCode(body []byte) []byte {
	var response map[string]json.RawMessage
	if json.Unmarshal(body, &response) != nil {
		return body
	}
	var object map[string]json.RawMessage
	if raw, ok := response["error"]; !ok || json.Unmarshal(raw, &object) != nil {
		return body
	}
	var message string
	if raw, ok := object["message"]; !ok || json.Unmarshal(raw, &message) != nil || !openai.IsContextLengthMessage(message) {
		return body
	}
	if code, ok := object["code"]; ok && !bytes.Equal(bytes.TrimSpace(code), []byte("null")) {
		return body
	}
	code, _ := json.Marshal(openai.ContextLengthExceededCode)
	object["code"] = code
	rawError, err := json.Marshal(object)
	if err != nil {
		return body
	}
	response["error"] = rawError
	updated, err := json.Marshal(response)
	if err != nil {
		return body
	}
	return updated
}

func withGzipResponsesContextLengthCode(body []byte) []byte {
	r, err := gzip.NewReader(bytes.NewReader(body))
	if err != nil {
		return body
	}
	defer r.Close()
	decoded, err := io.ReadAll(io.LimitReader(r, maxCloudErrorBodySize+1))
	if err != nil || len(decoded) > maxCloudErrorBodySize {
		return body
	}
	updated := withResponsesContextLengthCode(decoded)
	if bytes.Equal(updated, decoded) {
		return body
	}

	var compressed bytes.Buffer
	w := gzip.NewWriter(&compressed)
	if _, err := w.Write(updated); err != nil {
		return body
	}
	if err := w.Close(); err != nil {
		return body
	}
	return compressed.Bytes()
}

func copyProxyResponseBody(dst http.ResponseWriter, src io.Reader) error {
	flusher, canFlush := dst.(http.Flusher)
	buf := make([]byte, 32*1024)

	for {
		n, err := src.Read(buf)
		if n > 0 {
			if _, writeErr := dst.Write(buf[:n]); writeErr != nil {
				return writeErr
			}
			if canFlush {
				// TODO(drifkin): Consider conditional flushing so non-streaming
				// responses don't flush every write and can optimize throughput.
				flusher.Flush()
			}
		}

		if err != nil {
			if err == io.EOF {
				return nil
			}
			return err
		}
	}
}

// copyCloudChatResponse frames JSON records for compatibility writers and holds
// completion until EOF, including validation of the compression trailer.
func copyCloudChatResponse(w http.ResponseWriter, r io.Reader, stream bool) error {
	decoder := json.NewDecoder(r)
	var final json.RawMessage
	for {
		var data json.RawMessage
		if err := decoder.Decode(&data); err != nil {
			if err != io.EOF {
				return err
			}
			if final == nil {
				return io.ErrUnexpectedEOF
			}
			_, err = w.Write(final)
			return err
		}
		if final != nil {
			return errors.New("unexpected data after final cloud response")
		}
		var response struct {
			Done  bool   `json:"done"`
			Error string `json:"error"`
		}
		if err := json.Unmarshal(data, &response); err != nil {
			return err
		}
		if response.Error != "" {
			return errors.New(response.Error)
		}
		if response.Done {
			final = data
			continue
		}
		if !stream {
			return errors.New("incomplete non-streaming cloud response")
		}
		if _, err := w.Write(data); err != nil {
			return err
		}
	}
}

func isHopByHopHeader(name string) bool {
	_, ok := hopByHopHeaders[strings.ToLower(name)]
	return ok
}

func connectionHeaderTokens(header http.Header) map[string]struct{} {
	tokens := map[string]struct{}{}
	for _, raw := range header.Values("Connection") {
		for _, token := range strings.Split(raw, ",") {
			token = strings.TrimSpace(strings.ToLower(token))
			if token == "" {
				continue
			}
			tokens[token] = struct{}{}
		}
	}
	return tokens
}

func isConnectionTokenHeader(name string, tokens map[string]struct{}) bool {
	if len(tokens) == 0 {
		return false
	}
	_, ok := tokens[strings.ToLower(name)]
	return ok
}
