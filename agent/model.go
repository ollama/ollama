package agent

import (
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/types/model"
)

func ModelID(name string) string {
	base, prefixed := strings.CutPrefix(name, "cloud/")
	ref, err := modelref.ParseRef(base)
	if err != nil || (!prefixed && ref.Source != modelref.ModelSourceCloud) || ref.Source == modelref.ModelSourceLocal {
		return name
	}
	return strings.TrimSuffix(ref.Base, ":latest") + ":cloud"
}

func InteractiveModelID(name string, remote bool) string {
	// A resolved local model can literally be named cloud/foo.
	if remote {
		name = ModelID(name)
	}
	ref, err := modelref.ParseRef(name)
	if err != nil {
		return name
	}
	base := strings.TrimSuffix(ref.Base, ":latest")
	if remote || ref.Source == modelref.ModelSourceCloud {
		return base + ":cloud"
	}
	return base
}

func SupportsTasks(caps []model.Capability) bool {
	return slices.Contains(caps, model.CapabilityCompletion) && slices.Contains(caps, model.CapabilityTools)
}

// Allocation returns the smallest active context for this exact local model.
// An unknown or expired allocation cannot authorize automatic review.
func Allocation(name string, runners []api.ProcessModelResponse, now time.Time) int {
	ref, err := modelref.ParseRef(name)
	if err != nil || ref.Source == modelref.ModelSourceCloud {
		return 0
	}
	want := model.ParseName(ref.Base)
	size := 0
	for _, r := range runners {
		id := r.Name
		if id == "" {
			id = r.Model
		}
		parsed, err := modelref.ParseRef(id)
		if err != nil || parsed.Source == modelref.ModelSourceCloud || !model.ParseName(parsed.Base).EqualFold(want) {
			continue
		}
		if !r.ExpiresAt.IsZero() && !now.Before(r.ExpiresAt) || r.ContextLength <= 0 {
			return 0
		}
		if size == 0 || r.ContextLength < size {
			size = r.ContextLength
		}
	}
	return size
}

const (
	DefaultCloudReviewer       = "deepseek-v4.1-flash:cloud"
	LocalReviewerMinContext    = 128 * 1024
	LocalReviewerMinParameters = 20_000_000_000
)

// LargeEnoughToReview uses the numeric count from /api/show. Model tags and
// rounded display sizes aren't reliable, so an unknown count defaults to Ask.
func LargeEnoughToReview(info *api.ShowResponse) bool {
	if info == nil {
		return false
	}
	parameters, _ := info.ModelInfo["general.parameter_count"].(float64)
	return parameters >= LocalReviewerMinParameters
}

func DefaultReviewer(name string, cloud bool, allocated int, info *api.ShowResponse) string {
	if cloud || modelref.HasExplicitCloudSource(name) {
		return DefaultCloudReviewer
	}
	if allocated >= LocalReviewerMinContext && LargeEnoughToReview(info) {
		return InteractiveModelID(name, false)
	}
	return ""
}
