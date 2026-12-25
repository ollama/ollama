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
		{Model: "glm-5.3-flash:cloud", RequiredPlan: "pro"},
		{Model: "gemma4:12b", Description: "Agents", VRAMBytes: 11e9},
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
	if !c.Larger {
		t.Error("larger isn't set though qwen3.8:27b doesn't fit")
	}
	// The rest of what's here, without embedding models.
	if got := names(c.Others); len(got) != 1 || got[0] != "old" {
		t.Fatalf("others = %v", got)
	}
	if m, _ := c.Find("gemma4:12b"); !m.Installed || !m.Recommended || m.Description != "Agents" || m.Size != 9e9 {
		t.Errorf("gemma4:12b = %+v", m)
	}
	if m, _ := c.Find("gpt-oss:120b-cloud"); m.Label != "gpt-oss:120b" || !m.Cloud || !m.Recommended {
		t.Errorf("gpt-oss:120b-cloud = %+v", m)
	}
	if m, _ := c.Fallback("glm-5.3-flash:cloud"); m.Name != "gemma4:12b" {
		t.Errorf("fallback = %s", m.Name)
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

	// The one Ollama sized for the GPU leads, listed or not, and the rest are
	// those that fit the GPU, however much memory the computer has.
	pick := &api.LocalModelRecommendation{Model: "qwen3.5:9b-q4_K_M", ContextLength: 65536, VRAMBytes: 9e9}
	if got := names(Build(nil, recommended, Room{Bytes: 12e9, Pick: pick}).Recommended); strings.Join(got, " ") != "qwen3.5:9b-q4_K_M gemma4:12b qwen3.5:4b glm-5.3-flash:cloud" {
		t.Errorf("recommended on a 12 GB GPU = %v", got)
	}
	// One that's here is used first, rather than download another.
	if s, _ := Build(installed, recommended, Room{Bytes: 12e9, Pick: pick}).Suggested(); s.Name != "gemma4:12b" {
		t.Errorf("suggested with gemma4:12b here = %s", s.Name)
	}
	// Without a GPU the smallest leads.
	if got := names(Build(nil, recommended, Room{Bytes: 48e9, CPU: true}).Recommended); got[0] != "qwen3.5:4b" {
		t.Errorf("recommended without a GPU = %v", got)
	}

	glm, _ := c.Find("glm-5.3-flash:cloud")
	for _, tt := range []struct {
		signedIn bool
		plan     string
		want     string
	}{{false, "", "signin"}, {true, "free", "plan"}, {true, "pro", ""}, {true, "max", ""}} {
		if got := glm.Needs(tt.signedIn, tt.plan); got != tt.want {
			t.Errorf("needs(%v, %q) = %q, want %q", tt.signedIn, tt.plan, got, tt.want)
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
		{"401 unauthorized", &Problem{Kind: "signin"}},
		{`404 Not Found: model "fake" not found`, &Problem{Kind: "missing"}},
		{"dial tcp 127.0.0.1:11434: connect: connection refused", &Problem{Kind: "server"}},
		{`502 Bad Gateway: Post "https://ollama.com:443/api/chat": dial tcp: lookup ollama.com: no such host`, &Problem{Kind: "offline"}},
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
	if n.Title != "You've reached your weekly cloud limit" || n.URL != UpgradeURL {
		t.Errorf("notice = %+v", n)
	}
	if n := (Problem{Kind: "plan", Upgrade: true}).Notice("kimi-k3.1-pro"); n.Title != "kimi-k3.1-pro requires a plan or usage credits" || n.URL != PlansURL {
		t.Errorf("notice = %+v", n)
	}
}
