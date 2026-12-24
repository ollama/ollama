// Package catalog is the list of models a person picks from, the same in the
// app and the terminal: a few recommended models, each running on this
// computer when it can and in Ollama's cloud when it can't, then the other
// models here.
package catalog

import (
	"cmp"
	"context"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/types/model"
)

// Model is one choice.
type Model struct {
	Name string `json:"name"`
	// Label is the name to show.
	Label       string `json:"label"`
	Description string `json:"description,omitempty"`
	// Cloud models run in Ollama's cloud, and the rest on this computer.
	Cloud     bool `json:"cloud"`
	Installed bool `json:"installed"`
	// Size is what a local model takes: its download once installed, or
	// before that the memory it needs.
	Size    int64 `json:"size,omitempty"`
	Context int   `json:"context,omitempty"`
	// Plan is the plan a cloud model needs past free use, such as "pro".
	Plan        string `json:"plan,omitempty"`
	Recommended bool   `json:"recommended,omitempty"`
	// Also are other names the same model has here.
	Also []string `json:"also,omitempty"`
}

// maxRecommended is how many models the list recommends.
const maxRecommended = 5

// Catalog is what to pick from.
type Catalog struct {
	// Recommended are the few models to start with, the suggested one
	// first. Each runs here if this computer can run it or has it, and in
	// Ollama's cloud if it can't.
	Recommended []Model `json:"recommended"`
	// Others are the rest of the models here, newest first.
	Others []Model `json:"others"`
	// Larger is set when recommended models are too big to run here and
	// have no cloud version, so they're left out.
	Larger bool `json:"larger,omitempty"`

	// more are recommended models past the few shown, which Find still
	// finds.
	more []Model
}

// Client is the part of the Ollama API that Load uses.
type Client interface {
	List(context.Context) (*api.ListResponse, error)
	ModelRecommendationsExperimental(context.Context) (*api.ModelRecommendationsResponse, error)
	RunPickerExperimental(context.Context) (*api.RunPickerResponse, error)
}

// Room is what a computer has to run models with.
type Room struct {
	// Bytes is how big a model can be: the GPU's memory, or without one,
	// what the computer's own leaves for it. 0 is unknown.
	Bytes uint64
	// CPU says there's no GPU, so big models are slow even if they fit.
	CPU bool
	// Pick is the model Ollama sized for the GPU, as ollama run offers.
	Pick *api.LocalModelRecommendation
}

// RoomFor asks the server, which knows the GPU.
func RoomFor(ctx context.Context, client Client) Room {
	spare := Memory() / 4 * 3
	r, err := client.RunPickerExperimental(ctx)
	switch {
	case err != nil:
		// An older server doesn't say.
		return Room{Bytes: spare}
	case r.VRAM == 0:
		return Room{Bytes: spare, CPU: true}
	}
	return Room{Bytes: r.VRAM, Pick: r.Local}
}

// Load builds the catalog from what the server has and recommends.
func Load(ctx context.Context, client Client) (Catalog, error) {
	list, err := client.List(ctx)
	if err != nil {
		return Catalog{}, err
	}
	var recommended []api.ModelRecommendation
	if r, err := client.ModelRecommendationsExperimental(ctx); err == nil {
		recommended = r.Recommendations
	}
	return Build(list.Models, recommended, RoomFor(ctx, client)), nil
}

// Build lists the recommended models, placed by what this computer has and
// can run, and the other models here.
func Build(installed []api.ListModelResponse, recommended []api.ModelRecommendation, room Room) Catalog {
	var c Catalog
	if p := room.Pick; p != nil {
		recommended = slices.DeleteFunc(slices.Clone(recommended), func(r api.ModelRecommendation) bool { return Short(r.Model) == Short(p.Model) })
		recommended = append(recommended, api.ModelRecommendation{Model: p.Model, ContextLength: p.ContextLength, VRAMBytes: p.VRAMBytes})
	}
	have := make(map[string]api.ListModelResponse)
	for _, m := range installed {
		if len(m.Capabilities) > 0 && !slices.Contains(m.Capabilities, model.CapabilityCompletion) {
			continue
		}
		have[Short(m.Name)] = m
	}
	// cloud is the cloud version of each model by its name without the
	// cloud tag, recommended or here.
	cloud := make(map[string]string)
	for _, r := range recommended {
		if name := Short(r.Model); IsCloud(name) {
			cloud[Label(name)] = name
		}
	}
	for name, m := range have {
		if isCloud(m) {
			cloud[Label(name)] = cmp.Or(cloud[Label(name)], name)
		}
	}

	var local, remote []Model
	seen := make(map[string]bool)
	for _, r := range recommended {
		name := Short(r.Model)
		m := Model{Name: name, Label: Label(name), Description: r.Description, Context: r.ContextLength, Plan: r.RequiredPlan, Recommended: true, Cloud: IsCloud(name), Size: r.VRAMBytes}
		switch h, here := have[Label(name)]; {
		case here && !isCloud(h):
			// One here runs here.
			m.Name, m.Cloud, m.Plan, m.Installed, m.Size = Label(name), false, "", true, h.Size
		case m.Cloud:
			m.Installed = here
		case !Fits(m.Size, room.Bytes):
			// Too big here: its cloud version, if it has one.
			c.Larger = true
			cloudName, ok := cloud[name]
			if !ok {
				continue
			}
			m.Name, m.Cloud, m.Size = cloudName, true, 0
		}
		if seen[m.Name] {
			continue
		}
		seen[m.Name] = true
		if m.Cloud {
			remote = append(remote, m)
		} else {
			local = append(local, m)
		}
	}
	// Local ones first, largest first, then cloud ones in the order given;
	// the suggested one leads.
	slices.SortStableFunc(local, func(a, b Model) int { return cmp.Compare(b.Size, a.Size) })
	c.Recommended = slices.Concat(local, remote)
	if s, ok := c.suggest(room); ok {
		i := slices.IndexFunc(c.Recommended, func(m Model) bool { return m.Name == s.Name })
		c.Recommended = slices.Insert(slices.Delete(c.Recommended, i, i+1), 0, s)
	}
	if len(c.Recommended) > maxRecommended {
		c.more = c.Recommended[maxRecommended:]
		c.Recommended = c.Recommended[:maxRecommended]
		seen = make(map[string]bool)
		for _, m := range c.Recommended {
			seen[m.Name] = true
		}
	}

	var others []api.ListModelResponse
	for _, m := range installed {
		if _, ok := have[Short(m.Name)]; ok && !seen[Short(m.Name)] {
			others = append(others, m)
		}
	}
	slices.SortStableFunc(others, func(a, b api.ListModelResponse) int { return b.ModifiedAt.Compare(a.ModifiedAt) })
	for _, m := range others {
		name := Short(m.Name)
		item := Model{Name: name, Label: Label(name), Installed: true, Cloud: isCloud(m)}
		if !item.Cloud {
			item.Size = m.Size
		}
		c.Others = append(c.Others, item)
	}
	return c
}

func isCloud(m api.ListModelResponse) bool {
	return m.RemoteHost != "" || IsCloud(m.Name)
}

// Short leaves out the default tag, as Ollama names models.
func Short(name string) string {
	return strings.TrimSuffix(name, ":latest")
}

// Fits reports whether a model needing size bytes runs well in room bytes.
// Unknown sizes and room fit.
func Fits(size int64, room uint64) bool {
	return size <= 0 || room == 0 || uint64(size) <= room
}

// All lists every model, recommended first.
func (c Catalog) All() []Model {
	return slices.Concat(c.Recommended, c.Others)
}

// Find looks up a model by name.
func (c Catalog) Find(name string) (Model, bool) {
	name = Short(name)
	for _, m := range slices.Concat(c.All(), c.more) {
		if m.Name == name {
			return m, true
		}
	}
	return Model{}, false
}

// Fallback is the model on this computer to offer when the cloud can't
// answer for model: one installed, or else one to download.
func (c Catalog) Fallback(model string) (Model, bool) {
	var download *Model
	for _, m := range c.All() {
		if m.Cloud || m.Name == Short(model) {
			continue
		}
		if m.Installed {
			return m, true
		}
		if download == nil {
			download = &m
		}
	}
	if download != nil {
		return *download, true
	}
	return Model{}, false
}

// Suggested is the model to start with: the first recommended one.
func (c Catalog) Suggested() (Model, bool) {
	if len(c.Recommended) == 0 {
		return Model{}, false
	}
	return c.Recommended[0], true
}

// suggest picks the model to start with, which runs privately and needs no
// account where it can: the largest recommended model already here, or else the
// one Ollama sized for the GPU, or the largest that fits, or without a GPU, the
// smallest, or else the first in the cloud.
func (c Catalog) suggest(room Room) (Model, bool) {
	var here, pick, fits Model
	for _, m := range c.Recommended {
		switch {
		case m.Cloud:
		case m.Installed:
			if m.Size > here.Size && Fits(m.Size, room.Bytes) {
				here = m
			}
		case room.Pick != nil && m.Name == Short(room.Pick.Model):
			pick = m
		case fits.Name == "" || (m.Size > fits.Size) != room.CPU:
			fits = m
		}
	}
	for _, m := range append([]Model{here, pick, fits}, c.Recommended...) {
		if m.Name != "" {
			return m, true
		}
	}
	return Model{}, false
}

// IsCloud reports whether a model's name says it runs in Ollama's cloud.
func IsCloud(name string) bool {
	return modelref.HasExplicitCloudSource(Short(name))
}

// Label names a model for people: cloud models without their cloud tag,
// since they're shown as cloud models.
func Label(name string) string {
	name = Short(name)
	if base, ok := modelref.StripCloudSourceTag(name); ok {
		return Short(base)
	}
	return name
}

// Needs says what a model needs from the account before it runs: "signin",
// "plan", or nothing.
func (m Model) Needs(signedIn bool, plan string) string {
	switch {
	case !m.Cloud:
		return ""
	case !signedIn:
		return "signin"
	case !PlanSatisfies(plan, m.Plan):
		return "plan"
	}
	return ""
}

// PlanSatisfies reports whether a plan includes what required asks for.
// Usage credits can also pay for a model, which the server decides.
func PlanSatisfies(plan, required string) bool {
	required = strings.ToLower(strings.TrimSpace(required))
	if required == "" || required == "free" {
		return true
	}
	plan = strings.ToLower(strings.TrimSpace(plan))
	return plan != "" && plan != "free"
}
