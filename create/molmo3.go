package create

import (
	"encoding/json"
	"strings"
)

type molmo3ImportTransform struct{}

func newMolmo3ImportTransform(json.RawMessage) (quantizePolicy, error) {
	return molmo3ImportTransform{}, nil
}

func (molmo3ImportTransform) quantizationType(name string, shape []int32, requested string) string {
	if strings.HasPrefix(name, "model.vit.") || strings.HasPrefix(name, "model.connector.") {
		return ""
	}
	return GetTensorQuantization(name, shape, requested)
}
