package catalog

import (
	"regexp"
	"strings"

	internalcloud "github.com/ollama/ollama/internal/cloud"
)

// Where ollama.com sends people to change plans or billing.
const (
	UpgradeURL = "https://ollama.com/upgrade"
	PlansURL   = "https://ollama.com/plans"
	CreditsURL = "https://ollama.com/settings"
	BillingURL = "https://ollama.com/settings/billing"
)

// Problem is why a request was turned down, when the person can do
// something about it: turn on cloud, sign in, wait for a limit or upgrade, or sort out
// billing for Ollama's cloud, or here, download the model, start Ollama, get
// back online, or choose a smaller model.
type Problem struct {
	// Kind is cloud, signin, limit, plan, billing, team, missing, server,
	// offline, memory or stopped.
	Kind string `json:"kind"`
	// Reason is the limit reached: session, weekly, monthly, team, or max, the
	// most the person lets credits be bought for in a month.
	Reason string `json:"reason,omitempty"`
	// Upgrade is set when a plan would help.
	Upgrade bool `json:"upgrade,omitempty"`
}

var (
	limitReason  = regexp.MustCompile(`(session|weekly|monthly|team) usage limit`)
	unauthorized = regexp.MustCompile(`\b401\b|(?i)\b(unauthorized|not authenticated)\b`)
	// offline is a connection that can't be made, or was lost, as macOS and
	// Windows say it.
	offline = regexp.MustCompile(`no such host|network is unreachable|unreachable network|no route to host|connection reset by peer|forcibly closed|i/o timeout|handshake timeout`)
)

// ProblemOf reads an error as the agent passes it on, with the server's or
// ollama.com's own words in it.
func ProblemOf(message string) *Problem {
	m := strings.ToLower(message)
	switch {
	case strings.Contains(m, internalcloud.DisabledMessagePrefix):
		return &Problem{Kind: "cloud"}
	case strings.Contains(m, "team's usage credit"):
		return &Problem{Kind: "limit", Reason: "team"}
	case strings.Contains(m, "monthly max reached"):
		return &Problem{Kind: "limit", Reason: "max"}
	case strings.Contains(m, "not allowed by your team"), strings.Contains(m, "disabled by your team"):
		return &Problem{Kind: "team"}
	case strings.Contains(m, "usage limit"), strings.Contains(m, "request limit"):
		p := &Problem{Kind: "limit", Upgrade: strings.Contains(m, "upgrade") || strings.Contains(m, "subscribe")}
		if r := limitReason.FindStringSubmatch(m); r != nil {
			p.Reason = r[1]
		}
		return p
	case strings.Contains(m, "not included in your free usage"), strings.Contains(m, "subscribe and save"):
		return &Problem{Kind: "plan", Upgrade: true}
	case strings.Contains(m, "past due"), strings.Contains(m, "payment failed"), strings.Contains(m, "no longer active"), strings.Contains(m, "credit balance is empty"):
		return &Problem{Kind: "billing"}
	case unauthorized.MatchString(message):
		return &Problem{Kind: "signin"}
	case strings.Contains(m, "model") && strings.Contains(m, "not found"):
		return &Problem{Kind: "missing"}
	case strings.Contains(m, "connection refused"), strings.Contains(m, "actively refused"),
		// Lost with Ollama itself, on this computer.
		strings.Contains(m, "->127.0.0.1:"):
		return &Problem{Kind: "server"}
	case offline.MatchString(m):
		return &Problem{Kind: "offline"}
	case strings.Contains(m, "out of memory"), strings.Contains(m, "out-of-memory"), strings.Contains(m, "insufficient memory"), strings.Contains(m, "more system memory"):
		return &Problem{Kind: "memory"}
	case strings.Contains(m, "unexpectedly stopped"), strings.Contains(m, "unexpected eof"):
		return &Problem{Kind: "stopped"}
	}
	return nil
}

// Notice is what the app and the terminal say about a problem: what
// happened, what happens next, and the one link that fixes it.
type Notice struct {
	Title  string `json:"title"`
	Detail string `json:"detail,omitempty"`
	Link   string `json:"link,omitempty"`
	URL    string `json:"url,omitempty"`
}

// Notice words p for a model, or for web search, by its name.
func (p Problem) Notice(name string) Notice {
	switch p.Kind {
	case "cloud":
		return Notice{Title: "Cloud is off", Link: "Turn on cloud"}
	case "signin":
		return Notice{Title: "Sign in to use " + name, Detail: "An account is free. Cloud models require a plan or usage credits.", Link: "Sign in"}
	case "plan":
		return Notice{Title: name + " requires a plan or usage credits", Link: "See plans", URL: PlansURL}
	case "team":
		return Notice{Title: "Your team doesn't allow " + name, Detail: "Ask a team admin for access."}
	case "missing":
		return Notice{Title: "Couldn't find " + name}
	case "server":
		return Notice{Title: "Ollama isn't running", Detail: "Try again in a moment."}
	case "offline":
		return Notice{Title: "Couldn't reach Ollama Cloud", Detail: "Check your internet connection."}
	case "memory":
		return Notice{Title: "Not enough memory for " + name, Detail: "Close other apps and try again."}
	case "stopped":
		return Notice{Title: name + " stopped unexpectedly"}
	case "billing":
		return Notice{Title: "Your payment needs attention", Detail: "Update your payment method to keep using cloud models.", Link: "Update billing", URL: BillingURL}
	}

	if p.Reason == "team" {
		return Notice{Title: "Your team has reached its limit", Detail: "Ask an admin to add usage credits."}
	}
	if p.Reason == "max" {
		return Notice{Title: "You've reached your monthly limit for usage credits", Link: "Raise limit", URL: CreditsURL}
	}
	n := Notice{Title: "You've reached your limit"}
	if period := map[string]string{"session": "session", "weekly": "weekly", "monthly": "monthly"}[p.Reason]; period != "" {
		n.Title = "You've reached your " + period + " limit"
	}
	if p.Upgrade {
		n.Link, n.URL = "Upgrade for higher limits", UpgradeURL
	} else {
		n.Link, n.URL = "Add usage credits", CreditsURL
	}
	return n
}
