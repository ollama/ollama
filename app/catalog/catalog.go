// Package catalog is the list of models a person picks from: recommended ones,
// each running on this computer when it can and in Ollama's cloud when it can't,
// then the other models here.
package catalog

import (
	"cmp"
	"runtime"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/types/model"
)

// Model is one choice.
type Model struct {
	Name string `json:"name"`
	// Label is the name to show.
	Label string `json:"label"`
	// Cloud models run in Ollama's cloud, and the rest on this computer.
	Cloud     bool `json:"cloud"`
	Installed bool `json:"installed"`
	// Size is what a local model takes: its download once installed, or
	// before that the memory it needs.
	Size int64 `json:"size,omitempty"`
	// Download is how big a recommended model that isn't here is to download.
	Download    int64 `json:"download,omitempty"`
	Recommended bool  `json:"recommended,omitempty"`
	// Also are other names the same model has here.
	Also []string `json:"also,omitempty"`
}

// Catalog is what to pick from.
type Catalog struct {
	// Recommended are the models to start with, the suggested one
	// first. Each runs here if this computer can run it or has it, and in
	// Ollama's cloud if it can't.
	Recommended []Model `json:"recommended"`
	// Others are the rest of the models here, newest first.
	Others []Model `json:"others"`
}

// Smallest is the memory that the smallest recommended model needs.
const Smallest = 4 * format.GigaByte

// recommended are the models the app recommends: those in Ollama's cloud, then
// those that run here, with the memory each needs.
var recommended = []api.ModelRecommendation{
	{Model: "kimi-k3.1-pro:cloud"},
	{Model: "glm-5.4:cloud"},
	{Model: "inkling-2-small:cloud"},
	{Model: "deepseek-v4.1-flash:cloud"},
	{Model: "mistral-5-nano", VRAMBytes: 60 * format.GigaByte},
	{Model: "qwen4", VRAMBytes: 40 * format.GigaByte},
	{Model: "inkling-2-mini", VRAMBytes: 22 * format.GigaByte},
	{Model: "gemma4:12b", VRAMBytes: 11 * format.GigaByte},
	{Model: "gemma4:e4b", VRAMBytes: 7 * format.GigaByte},
	{Model: "gemma4:e2b", VRAMBytes: Smallest},
}

// starters are the models to start with, best first: the first that fits. The
// build of gemma4:e2b that Macs get by that name doesn't fit those with 8 GB,
// so they have the smaller one.
var starters = []string{"inkling-2-mini", "gemma4:e4b", "gemma4:e2b", smallMacModel}

const smallMacModel = "gemma4:e2b-it-q4_K_M"

// downloads are how big the recommended models are to download: most computers'
// builds, and those Macs get by the same names.
var downloads = map[string][2]int64{
	"mistral-5-nano": {53_016_193_764, 53_809_117_513},
	"qwen4":          {36_981_025_185, 36_682_127_319},
	"inkling-2-mini": {19_019_130_070, 19_569_275_529},
	"gemma4:12b":     {8_021_618_699, 7_714_091_072},
	"gemma4:e4b":     {6_583_656_264, 9_461_575_918},
	"gemma4:e2b":     {4_587_156_264, 7_476_594_888},
	smallMacModel:    {4_587_156_264, 4_587_156_264},
}

// Download is how big a recommended model is to download here, or 0 for others.
func Download(name string) int64 {
	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
		return downloads[name][1]
	}
	return downloads[name][0]
}

// Room is what a computer has to run models with.
type Room struct {
	// Bytes is how big a model can be: the GPU's memory, or without one,
	// what the computer's own leaves for it. 0 is unknown.
	Bytes uint64
	// CPU says there's no GPU, so big models are slow even if they fit.
	CPU bool
}

// New is the catalog for a computer with this room and these models.
func New(installed []api.ListModelResponse, room Room) Catalog {
	models := slices.Clone(recommended)
	if runtime.GOOS == "darwin" && room.Bytes > 0 && room.Bytes < 8*format.GigaByte {
		i := slices.IndexFunc(models, func(m api.ModelRecommendation) bool { return m.Model == "gemma4:e2b" })
		models[i].Model = smallMacModel
	}
	return Build(installed, models, room)
}

// Build lists the recommended models, placed by what this computer has and
// can run, and the other models here.
func Build(installed []api.ListModelResponse, recommended []api.ModelRecommendation, room Room) Catalog {
	var c Catalog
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
		m := Model{Name: name, Label: Label(name), Recommended: true, Cloud: IsCloud(name), Size: r.VRAMBytes}
		if name == smallMacModel {
			m.Label = "gemma4:e2b"
		}
		switch h, here := have[Label(name)]; {
		case here && !isCloud(h):
			// One here runs here.
			m.Name, m.Cloud, m.Installed, m.Size = Label(name), false, true, h.Size
		case m.Cloud:
			m.Installed = here
		case here:
			// A remote alias already owns this local name. List it
			// with the other installed models, never as a local download.
			continue
		case !Fits(m.Size, room.Bytes):
			// Too big here: its cloud version, if it has one.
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
			if !m.Installed {
				m.Download = Download(name)
			}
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
	for _, m := range c.All() {
		if m.Name == name {
			return m, true
		}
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
// first of starters that fits, or else any that fits, or else the first in the
// cloud.
func (c Catalog) suggest(room Room) (Model, bool) {
	var here Model
	for _, m := range c.Recommended {
		if !m.Cloud && m.Installed && m.Size > here.Size && Fits(m.Size, room.Bytes) {
			here = m
		}
	}
	if here.Name != "" {
		return here, true
	}
	for _, name := range starters {
		if (room.CPU || room.Bytes == 0) && name == starters[0] {
			// It's slow without a GPU, and big if that isn't known.
			continue
		}
		if m, ok := c.Find(name); ok && m.Recommended {
			return m, true
		}
	}
	if len(c.Recommended) == 0 {
		return Model{}, false
	}
	return c.Recommended[0], true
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

// Said is a model's label in a sentence, where the build of gemma4:e2b that
// Macs with 8 GB have goes by the same name.
func Said(name string) string {
	if name == smallMacModel {
		return "gemma4:e2b"
	}
	return Label(name)
}
