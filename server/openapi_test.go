package server

import (
	"net/http"
	"os"
	"regexp"
	"sort"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"gopkg.in/yaml.v3"
)

// openapiMethods are the path-item keys that OpenAPI treats as operations.
var openapiMethods = map[string]bool{
	"get":     true,
	"put":     true,
	"post":    true,
	"delete":  true,
	"options": true,
	"head":    true,
	"patch":   true,
	"trace":   true,
}

// cloudOnlyPaths are documented in docs/openapi.yaml for Ollama's cloud API
// (ollama.com). The local server does not serve them, so they are not expected
// to appear among the routes registered by GenerateRoutes.
var cloudOnlyPaths = map[string]bool{
	"/api/web_search": true,
	"/api/web_fetch":  true,
}

type routeKey struct {
	method string
	path   string
}

// TestOpenAPICoversRoutes keeps docs/openapi.yaml in sync with the routes the
// server actually serves. It fails in both directions: a route that is served
// but undocumented, and a documented route the server no longer serves.
func TestOpenAPICoversRoutes(t *testing.T) {
	handler, err := (&Server{}).GenerateRoutes()
	if err != nil {
		t.Fatalf("GenerateRoutes: %v", err)
	}

	engine, ok := handler.(*gin.Engine)
	if !ok {
		t.Fatalf("GenerateRoutes returned %T, want *gin.Engine", handler)
	}

	documented := make(map[routeKey]bool)
	for path, item := range readOpenAPISpec(t) {
		for method := range item {
			if openapiMethods[method] {
				documented[routeKey{strings.ToUpper(method), path}] = true
			}
		}
	}

	served := make(map[routeKey]bool)
	var missing []string
	for _, r := range engine.Routes() {
		key := routeKey{r.Method, openapiPath(r.Path)}
		served[key] = true

		// HEAD is documented implicitly through the matching GET operation.
		if r.Method == http.MethodHead {
			continue
		}

		if isInternalRoute(key.path) {
			continue
		}

		if !documented[key] {
			missing = append(missing, key.method+" "+key.path)
		}
	}

	var stale []string
	for key := range documented {
		if !served[key] && !cloudOnlyPaths[key.path] {
			stale = append(stale, key.method+" "+key.path)
		}
	}

	sort.Strings(missing)
	sort.Strings(stale)

	if len(missing) > 0 {
		t.Errorf("routes served but not documented in docs/openapi.yaml:\n\t%s", strings.Join(missing, "\n\t"))
	}

	if len(stale) > 0 {
		t.Errorf("routes documented in docs/openapi.yaml but not served:\n\t%s", strings.Join(stale, "\n\t"))
	}
}

// TestOpenAPIRefsResolve guards the schema references in docs/openapi.yaml.
// The parity test above only checks paths and methods, so a typo in a $ref
// would otherwise only surface when a client generator or docs build runs.
func TestOpenAPIRefsResolve(t *testing.T) {
	b, err := os.ReadFile("../docs/openapi.yaml")
	if err != nil {
		t.Fatalf("read docs/openapi.yaml: %v", err)
	}

	var doc struct {
		Components struct {
			Schemas map[string]yaml.Node `yaml:"schemas"`
		} `yaml:"components"`
	}

	if err := yaml.Unmarshal(b, &doc); err != nil {
		t.Fatalf("parse docs/openapi.yaml: %v", err)
	}

	ref := regexp.MustCompile(`#/components/schemas/([A-Za-z0-9_]+)`)
	var unresolved []string
	for _, m := range ref.FindAllStringSubmatch(string(b), -1) {
		if _, ok := doc.Components.Schemas[m[1]]; !ok {
			unresolved = append(unresolved, m[1])
		}
	}

	sort.Strings(unresolved)
	if len(unresolved) > 0 {
		t.Errorf("docs/openapi.yaml references undefined schemas:\n\t%s", strings.Join(unresolved, "\n\t"))
	}
}

// isInternalRoute reports whether path is served for Ollama's own client
// proxy rather than as part of the public API.
func isInternalRoute(path string) bool {
	return strings.HasPrefix(path, "/api/codex/")
}

// openapiPath converts gin's "/api/blobs/:digest" style to OpenAPI's
// "/api/blobs/{digest}" style.
func openapiPath(path string) string {
	parts := strings.Split(path, "/")
	for i, part := range parts {
		if strings.HasPrefix(part, ":") || strings.HasPrefix(part, "*") {
			parts[i] = "{" + part[1:] + "}"
		}
	}

	return strings.Join(parts, "/")
}

func readOpenAPISpec(t *testing.T) map[string]map[string]yaml.Node {
	t.Helper()

	b, err := os.ReadFile("../docs/openapi.yaml")
	if err != nil {
		t.Fatalf("read docs/openapi.yaml: %v", err)
	}

	var doc struct {
		Paths map[string]map[string]yaml.Node `yaml:"paths"`
	}

	if err := yaml.Unmarshal(b, &doc); err != nil {
		t.Fatalf("parse docs/openapi.yaml: %v", err)
	}

	return doc.Paths
}
