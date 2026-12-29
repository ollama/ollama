package agent

import (
	"fmt"
	"strings"

	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/types/model"
)

func ReviewerOverride(name string) (string, error) {
	if name == "" {
		return "", nil
	}
	name = ModelID(strings.TrimSpace(name))
	ref, err := modelref.ParseRef(name)
	if err != nil || ref.Base == "" || !model.ParseName(ref.Base).IsValid() {
		return "", fmt.Errorf("invalid review model %q", name)
	}
	return name, nil
}
