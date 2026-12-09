package agent

import (
	"encoding/json"
	"fmt"
	"strings"
)

type reviewSpec struct {
	Models []struct{ ID string }
}

var reviewContract = func() reviewSpec {
	var contract reviewSpec
	data, err := extensions.ReadFile("review-contract.json")
	if err != nil {
		panic(err)
	}
	if err := json.Unmarshal(data, &contract); err != nil {
		panic(err)
	}
	return contract
}()

func reviewerOverride(name string) (string, error) {
	if name == "" {
		return "", nil
	}
	name = strings.TrimSuffix(name, ":cloud")
	for _, option := range reviewContract.Models {
		if name == option.ID {
			return name, nil
		}
	}
	return "", fmt.Errorf("unsupported Auto reviewer %q", name)
}
