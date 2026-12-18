package launch

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestPickRunModel(t *testing.T) {
	const tag = "gemma4:e4b-it-q4_K_M"
	pick := &api.LocalModelRecommendation{Model: tag, ContextLength: 128 << 10}
	catalog := []api.ModelRecommendation{
		{Model: "foo:cloud", ContextLength: 32768, MaxOutputTokens: 8192},
		{Model: "plain", Description: "standard"},
		{Model: tag, Description: "duplicate"},
	}
	for _, tc := range []struct {
		name     string
		local    *api.LocalModelRecommendation
		choose   string
		disabled bool
		wantPick bool
		status   int
	}{
		{"offline installed", pick, tag, true, true, 200},
		{"select another", pick, "other", false, true, 200},
		{"no matching hardware", nil, tag, false, false, 200},
		{"older server", nil, tag, false, false, 404},
		{"unavailable", nil, tag, true, false, 503},
		{"bad window", &api.LocalModelRecommendation{Model: tag}, tag, true, false, 200},
		{"cloud alias", &api.LocalModelRecommendation{Model: "foo:cloud", ContextLength: 128 << 10}, tag, false, false, 200},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setLaunchTestHome(t, t.TempDir())
			withLauncherHooks(t)
			var pickerCalls, catalogCalls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/tags":
					json.NewEncoder(w).Encode(api.ListResponse{Models: []api.ListModelResponse{{Name: "other:latest"}, {Name: tag}}})
				case "/api/status":
					json.NewEncoder(w).Encode(map[string]any{"cloud": map[string]bool{"disabled": tc.disabled}})
				case "/api/experimental/run-picker":
					pickerCalls.Add(1)
					if tc.status != http.StatusOK {
						http.Error(w, http.StatusText(tc.status), tc.status)
						return
					}
					json.NewEncoder(w).Encode(api.RunPickerResponse{Local: tc.local, Recommendations: catalog})
				case "/api/experimental/model-recommendations":
					catalogCalls.Add(1)
					json.NewEncoder(w).Encode(api.ModelRecommendationsResponse{Recommendations: catalog})
				case "/api/show":
					json.NewEncoder(w).Encode(api.ShowResponse{})
				default:
					http.NotFound(w, r)
				}
			}))
			defer server.Close()
			t.Setenv("OLLAMA_HOST", server.URL)
			DefaultSingleSelectorWithUpdates = nil
			DefaultSingleSelector = func(_ string, items []SelectionItem, _ string) (string, error) {
				names := selectionItemNames(items)
				if len(items) == 0 || (items[0].Name == tag) != tc.wantPick || slices.Contains(names, "foo:cloud") == tc.disabled {
					t.Fatalf("picker rows: %v", names)
				}
				if tc.wantPick && (items[0].Label != "gemma4:e4b" || !items[0].Recommended || items[0].Description != "Recommended for this computer" || slices.Contains(names[1:], tag)) {
					t.Fatalf("unexpected local recommendation: %+v", items)
				}
				return tc.choose, nil
			}
			got, picker, err := PickRunModel(t.Context())
			if err != nil || got != tc.choose || (picker.Local != nil) != (tc.wantPick && got == tag) {
				t.Fatalf("selected %q local %+v error %v", got, picker.Local, err)
			}
			var wantCatalog int32
			if tc.status == http.StatusNotFound {
				wantCatalog = 1
			}
			if pickerCalls.Load() != 1 || catalogCalls.Load() != wantCatalog {
				t.Fatalf("run picker calls %d, shared catalog calls %d", pickerCalls.Load(), catalogCalls.Load())
			}
			if tc.status == http.StatusOK && !slices.Equal(picker.Recommendations, catalog) {
				t.Fatalf("missing initial catalog: %+v", picker.Recommendations)
			}
			c, err := newLauncherClient(LaunchPolicy{})
			if err != nil {
				t.Fatal(err)
			}
			if names := c.recommendations(t.Context()); len(names) != 3 || names[0].Name != "foo:cloud" || names[2].Description != "duplicate" || names[2].Label != "" {
				t.Errorf("ordinary launcher recommendations changed: %+v", names)
			}
			if pickerCalls.Load() != 1 || catalogCalls.Load() != wantCatalog+1 {
				t.Errorf("ordinary launcher used the run picker")
			}
		})
	}
}
