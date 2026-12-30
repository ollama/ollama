package agent

import (
	"context"
	"net/http"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
)

// loadClient notes how many tools each request has, and answers those with some with status.
type loadClient struct {
	status int
	tools  []int
}

func (c *loadClient) Chat(_ context.Context, req *api.ChatRequest, _ api.ChatResponseFunc) error {
	c.tools = append(c.tools, len(req.Tools))
	if len(req.Tools) > 0 && c.status != http.StatusOK {
		return api.StatusError{StatusCode: c.status}
	}
	return nil
}

func TestLoadModel(t *testing.T) {
	for _, tc := range []struct {
		tools  bool
		status int
		want   []int
		failed bool
	}{
		{false, http.StatusOK, []int{0}, false},
		{true, http.StatusOK, []int{1}, false},
		{true, http.StatusBadRequest, []int{1, 0}, false}, // the model doesn't support tools
		{true, http.StatusNotFound, []int{1}, true},
	} {
		c := &loadClient{status: tc.status}
		err := LoadModel(t.Context(), c, "model", nil, tc.tools)
		if !slices.Equal(c.tools, tc.want) || (err != nil) != tc.failed {
			t.Errorf("%+v: tools per request = %v, error = %v", tc, c.tools, err)
		}
	}
}

func TestReviewerOverride(t *testing.T) {
	for _, tc := range []struct{ input, want string }{
		{"", ""},
		{"deepseek-v4.1-flash:cloud", "deepseek-v4.1-flash:cloud"},
		{"glm-5.3", "glm-5.3"},
		{"custom", "custom"},
		{"org/custom:q4:local", "org/custom:q4:local"},
		{"cloud/org/custom:q4", "org/custom:q4:cloud"},
		{"cloud/literal:local", "cloud/literal:local"},
	} {
		if got, err := ReviewerOverride(tc.input); got != tc.want || err != nil {
			t.Errorf("ReviewerOverride(%q) = %q, %v, want %q", tc.input, got, err, tc.want)
		}
	}
	for _, name := range []string{":local", ":cloud", "model:local:cloud", "two names"} {
		if _, err := ReviewerOverride(name); err == nil {
			t.Errorf("ReviewerOverride(%q) should reject an invalid model", name)
		}
	}
}

func TestInteractiveModelID(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		remote     bool
	}{
		{"inkling-2-mini:latest", "inkling-2-mini", false},
		{"org/gemma:31b", "org/gemma:31b", false},
		{"gemma:31b:local", "gemma:31b", false},
		{"cloud/literal:latest", "cloud/literal", false},
		{"cloud/org/gemma:31b", "org/gemma:31b:cloud", true},
		{"org/gemma:31b:cloud", "org/gemma:31b:cloud", false},
		{"alias:latest", "alias:cloud", true},
	} {
		if got := InteractiveModelID(tc.name, tc.remote); got != tc.want {
			t.Errorf("InteractiveModelID(%q, %t) = %q, want %q", tc.name, tc.remote, got, tc.want)
		}
	}
}

func TestCloudModelID(t *testing.T) {
	for input, want := range map[string]string{
		"cloud/kimi-k3.1-pro":      "kimi-k3.1-pro:cloud",
		"kimi-k3.1-pro:cloud":      "kimi-k3.1-pro:cloud",
		"cloud/org/model:120b":     "org/model:120b:cloud",
		"org/model:120b-cloud":     "org/model:120b:cloud",
		"org/model:latest:cloud":   "org/model:cloud",
		"localhost:5000/org/model": "localhost:5000/org/model",
		"inkling-2-mini:latest":    "inkling-2-mini:latest",
	} {
		if got := ModelID(input); got != want {
			t.Errorf("ModelID(%q) = %q, want %q", input, got, want)
		}
	}
}
