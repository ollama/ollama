//go:build windows || darwin

package ui

import (
	"context"
	"errors"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
)

// ModelList is the model menu: what runs on this computer, what it can
// download, and what runs in the cloud, placed by what this computer can
// run.
type ModelList struct {
	Models  []catalog.Model `json:"models"`
	Machine string          `json:"machine,omitempty"`
	Memory  uint64          `json:"memory,omitempty"`
}

func models(ctx context.Context, client *api.Client) (ModelList, error) {
	c, err := catalog.Load(ctx, client)
	if err != nil {
		return ModelList{}, err
	}
	all := c.All()
	if all == nil {
		all = []catalog.Model{}
	}
	return ModelList{Models: all, Machine: c.Machine, Memory: c.Memory}, nil
}

// Efforts are how hard a model can think: off, on, or its levels; and how
// hard it thinks unless told, when Ollama says.
type Efforts struct {
	Levels  []string `json:"levels"`
	Default string   `json:"default,omitempty"`
}

// efforts lists how hard a model can think, from what Ollama says about
// it.
func efforts(ctx context.Context, client *api.Client, model string) Efforts {
	show, err := client.Show(ctx, &api.ShowRequest{Model: model})
	if err != nil {
		return Efforts{Levels: []string{"off", "low", "medium", "high"}}
	}
	if !slices.Contains(show.Capabilities, "thinking") {
		return Efforts{Levels: []string{"off"}, Default: "off"}
	}
	var offered []string
	var def string
	if show.Thinking != nil {
		for _, v := range show.Thinking.Values {
			if e := effort(v); e != "" && !slices.Contains(offered, e) {
				offered = append(offered, e)
			}
		}
		def = effort(show.Thinking.Default)
	}
	if slices.ContainsFunc(offered, func(e string) bool { return e != "off" && e != "on" }) {
		offered = slices.DeleteFunc(offered, func(e string) bool { return e == "on" })
	}
	if len(offered) == 0 {
		return Efforts{Levels: []string{"off", "low", "medium", "high"}}
	}
	if !slices.Contains(offered, def) {
		def = ""
	}
	return Efforts{Levels: offered, Default: def}
}

// effort is one of Ollama's thinking values as an effort: off, on, or a
// level.
func effort(v any) string {
	switch v := v.(type) {
	case bool:
		return map[bool]string{false: "off", true: "on"}[v]
	case string:
		if v == "none" {
			return "off"
		}
		return v
	}
	return ""
}

// Account says whether this computer is signed in to ollama.com, and
// where to sign in if not. Avatar is the person's picture on ollama.com,
// if they have one.
type Account struct {
	SignedIn  bool   `json:"signedIn"`
	Name      string `json:"name,omitempty"`
	Email     string `json:"email,omitempty"`
	Plan      string `json:"plan,omitempty"`
	Avatar    string `json:"avatar,omitempty"`
	SigninURL string `json:"signinUrl,omitempty"`
}

func account(ctx context.Context, client *api.Client) Account {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	u, err := client.Whoami(ctx)
	if err == nil && u != nil && u.Name != "" {
		return Account{SignedIn: true, Name: u.Name, Email: u.Email, Plan: u.Plan, Avatar: avatar(u.AvatarURL)}
	}
	var auth api.AuthorizationError
	if errors.As(err, &auth) && auth.SigninURL != "" {
		return Account{SigninURL: auth.SigninURL}
	}
	return Account{}
}

// avatar is the address of a picture ollama.com names, which may be a path
// on ollama.com.
func avatar(url string) string {
	switch {
	case url == "":
		return ""
	case strings.HasPrefix(url, "https://"), strings.HasPrefix(url, "http://"):
		return url
	}
	return OllamaDotCom + "/" + strings.TrimPrefix(url, "/")
}
