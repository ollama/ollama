package agent

import (
	"testing"
)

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
