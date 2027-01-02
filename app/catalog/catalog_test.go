package catalog

import (
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

func names(models []Model) []string {
	var out []string
	for _, m := range models {
		out = append(out, m.Name)
	}
	return out
}

func TestBuild(t *testing.T) {
	now := time.Now()
	installed := []api.ListModelResponse{
		{Name: "old:latest", Size: 2e9, ModifiedAt: now.Add(-time.Hour)},
		{Name: "gemma4:12b", Size: 9e9, ModifiedAt: now},
		{Name: "nomic-embed-text:latest", Capabilities: []model.Capability{model.CapabilityEmbedding}},
		{Name: "gpt-oss:120b-cloud", RemoteHost: "https://ollama.com:443"},
	}
	recommended := []api.ModelRecommendation{
		{Model: "glm-5.3-flash:cloud"},
		{Model: "gemma4:12b", VRAMBytes: 11e9},
		{Model: "qwen3.5:4b", VRAMBytes: 6e9},
		{Model: "qwen3.8:27b", VRAMBytes: 28e9},
		{Model: "gpt-oss:120b", VRAMBytes: 70e9},
	}
	c := Build(installed, recommended, Room{Bytes: 12e9})

	// The model here leads, then what fits here, then the cloud. A model
	// too big for 16 GB runs in the cloud when it can, here gpt-oss:120b,
	// and is left out when it can't.
	if got := names(c.Recommended); strings.Join(got, " ") != "gemma4:12b qwen3.5:4b glm-5.3-flash:cloud gpt-oss:120b-cloud" {
		t.Fatalf("recommended = %v", got)
	}
	// The rest of what's here, without embedding models.
	if got := names(c.Others); len(got) != 1 || got[0] != "old" {
		t.Fatalf("others = %v", got)
	}
	if m, _ := c.Find("gemma4:12b"); !m.Installed || !m.Recommended || m.Size != 9e9 {
		t.Errorf("gemma4:12b = %+v", m)
	}
	if m, _ := c.Find("gpt-oss:120b-cloud"); m.Label != "gpt-oss:120b" || !m.Cloud || !m.Recommended {
		t.Errorf("gpt-oss:120b-cloud = %+v", m)
	}

	// With nothing here, the largest that fits leads, and on a big computer
	// gpt-oss:120b runs here.
	if got := names(Build(nil, recommended, Room{Bytes: 12e9}).Recommended); got[0] != "gemma4:12b" {
		t.Errorf("recommended with nothing here = %v", got)
	}
	if got := names(Build(nil, recommended, Room{Bytes: 96e9}).Recommended); strings.Join(got, " ") != "gpt-oss:120b qwen3.8:27b gemma4:12b qwen3.5:4b glm-5.3-flash:cloud" {
		t.Errorf("recommended on 128 GB = %v", got)
	}
	// A small computer leads with the cloud.
	if got := names(Build(nil, recommended, Room{Bytes: 3e9}).Recommended); got[0] != "glm-5.3-flash:cloud" {
		t.Errorf("recommended on 4 GB = %v", got)
	}
}

func TestRemoteAliasIsNotALocalRecommendation(t *testing.T) {
	here := []api.ListModelResponse{{Name: "gemma4:e4b", RemoteHost: "https://ollama.com"}}
	c := Build(here, recommended, Room{Bytes: 12e9})
	if m, ok := c.Find("gemma4:e4b"); !ok || !m.Cloud || !m.Installed {
		t.Errorf("remote alias = %+v", m)
	}
	if m, ok := c.Suggested(); !ok || m.Cloud || m.Name == "gemma4:e4b" {
		t.Errorf("suggested %+v instead of a local model", m)
	}
}

// The app starts on the best of a few models that fits, or on one that's here.
func TestSuggested(t *testing.T) {
	for _, tt := range []struct {
		name string
		room Room
		here string
		want string
	}{
		{name: "96 GB Mac", room: Room{Bytes: 77e9}, want: "inkling-2-mini"},
		{name: "32 GB Mac", room: Room{Bytes: 22.9e9}, want: "inkling-2-mini"},
		{name: "24 GB Mac", room: Room{Bytes: 19.3e9}, want: "gemma4:e4b"},
		{name: "16 GB Mac", room: Room{Bytes: 11.4e9}, want: "gemma4:e4b"},
		{name: "24 GB GPU", room: Room{Bytes: 25.7e9}, want: "inkling-2-mini"},
		{name: "8 GB GPU", room: Room{Bytes: 8.5e9}, want: "gemma4:e4b"},
		{name: "6 GB GPU", room: Room{Bytes: 6.4e9}, want: "gemma4:e2b"},
		{name: "2 GB GPU", room: Room{Bytes: 2.1e9}, want: "kimi-k3.1-pro:cloud"},
		{name: "no GPU", room: Room{Bytes: 48e9, CPU: true}, want: "gemma4:e4b"},
		{name: "unknown", want: "gemma4:e4b"},
		{name: "one here", room: Room{Bytes: 77e9}, here: "gemma4:12b", want: "gemma4:12b"},
	} {
		var here []api.ListModelResponse
		if tt.here != "" {
			here = append(here, api.ListModelResponse{Name: tt.here, Size: 8e9})
		}
		if m, _ := Build(here, recommended, tt.room).Suggested(); m.Name != tt.want {
			t.Errorf("%s: suggested %s, want %s", tt.name, m.Name, tt.want)
		}
	}
}

// Each recommended model says how big its download is, until it's here.
func TestDownloads(t *testing.T) {
	c := Build([]api.ListModelResponse{{Name: "gemma4:12b", Size: 8e9}}, recommended, Room{Bytes: 96e9})
	for _, m := range c.All() {
		if (m.Download > 0) != (!m.Cloud && !m.Installed) {
			t.Errorf("%s: download = %d", m.Name, m.Download)
		}
	}
}

// A Mac with 8 GB has its own build of gemma4:e2b, by the same name, before and
// after it's downloaded.
func TestSmallMacModel(t *testing.T) {
	for _, here := range [][]api.ListModelResponse{nil, {{Name: smallMacModel, Size: 4.6e9}}} {
		c := Build(here, []api.ModelRecommendation{{Model: smallMacModel, VRAMBytes: 4e9}}, Room{Bytes: 5.7e9})
		if all := c.All(); len(all) != 1 || all[0].Name != smallMacModel || all[0].Label != "gemma4:e2b" || all[0].Installed != (here != nil) {
			t.Errorf("with %d here, listed %+v", len(here), all)
		}
	}
}

func TestProblemOf(t *testing.T) {
	for _, tt := range []struct {
		message string
		want    *Problem
	}{
		{"429 you (jo) have reached your weekly usage limit, upgrade for higher limits: https://ollama.com/upgrade", &Problem{Kind: "limit", Reason: "weekly", Upgrade: true}},
		{"you (jo) have reached your session usage limit, add usage credits: https://ollama.com/settings", &Problem{Kind: "limit", Reason: "session"}},
		{"402 this model is not included in your free usage, add usage credits or subscribe and save up to 66%: https://ollama.com/plans", &Problem{Kind: "plan", Upgrade: true}},
		{"your subscription payment is past due. update your payment method: https://ollama.com/settings/billing", &Problem{Kind: "billing"}},
		{"429 Too Many Requests: usage credits auto reload monthly max reached, increase your monthly max or add usage credits at https://ollama.com/settings", &Problem{Kind: "limit", Reason: "max"}},
		{"402 Payment Required: your team's usage credit balance is empty, contact an admin to add usage credits", &Problem{Kind: "limit", Reason: "team"}},
		{"403 Forbidden: your subscription is no longer active. renew it at https://ollama.com/settings/billing", &Problem{Kind: "billing"}},
		{"403 Forbidden: this model is not allowed by your team, contact a team admin to request access", &Problem{Kind: "team"}},
		{"403 Forbidden: web search and fetch are disabled by your team, contact a team admin to request access", &Problem{Kind: "team"}},
		{"403 Forbidden: ollama cloud is disabled: remote inference is unavailable", &Problem{Kind: "cloud"}},
		{"401 unauthorized", &Problem{Kind: "signin"}},
		{`404 Not Found: model "fake" not found`, &Problem{Kind: "missing"}},
		{"dial tcp 127.0.0.1:11434: connect: connection refused", &Problem{Kind: "server"}},
		{`502 Bad Gateway: Post "https://ollama.com:443/api/chat": dial tcp: lookup ollama.com: no such host`, &Problem{Kind: "offline"}},
		{`502 Bad Gateway: Post "https://ollama.com:443/api/chat": read tcp 10.0.0.2:5000->34.36.133.15:443: read: connection reset by peer`, &Problem{Kind: "offline"}},
		{"read tcp 10.0.0.2:5000->34.36.133.15:443: wsarecv: An existing connection was forcibly closed by the remote host.", &Problem{Kind: "offline"}},
		{"dial tcp [2001:db8::1]:443: connectex: A socket operation was attempted to an unreachable network.", &Problem{Kind: "offline"}},
		{`Post "http://127.0.0.1:11434/api/chat": read tcp 127.0.0.1:5000->127.0.0.1:11434: read: connection reset by peer`, &Problem{Kind: "server"}},
		{"500 Internal Server Error: llama-server reported out-of-memory during startup: failed to allocate buffer", &Problem{Kind: "memory"}},
		{"500 Internal Server Error: model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details", &Problem{Kind: "stopped"}},
		{"generation stream ended before receiving done: unexpected EOF", &Problem{Kind: "stopped"}},
		{"took 401ms", nil},
		{"Add usage credits to use web search, or subscribe and save up to 66%: https://ollama.com/plans", &Problem{Kind: "plan", Upgrade: true}},
		{"you have reached your web search request limit, upgrade for higher limits: https://ollama.com/upgrade", &Problem{Kind: "limit", Upgrade: true}},
	} {
		got := ProblemOf(tt.message)
		if (got == nil) != (tt.want == nil) || (got != nil && *got != *tt.want) {
			t.Errorf("ProblemOf(%q) = %+v, want %+v", tt.message, got, tt.want)
		}
	}
}

func TestNotice(t *testing.T) {
	n := Problem{Kind: "limit", Reason: "weekly", Upgrade: true}.Notice("glm-5.3-flash")
	if n.Title != "You've reached your weekly limit" || n.URL != UpgradeURL {
		t.Errorf("notice = %+v", n)
	}
	if n := (Problem{Kind: "plan", Upgrade: true}).Notice("kimi-k3.1-pro"); n.Title != "kimi-k3.1-pro requires a plan or usage credits" || n.URL != PlansURL {
		t.Errorf("notice = %+v", n)
	}
}
