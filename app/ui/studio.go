//go:build windows || darwin

package ui

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

// Studio runs one explicit, local task at a time in the UI. Its inputs and
// outputs aren't added to chat history or the prompt of any other model.
type studioRequest struct {
	installedAction
	Task     string        `json:"task"`
	Inputs   []studioInput `json:"inputs"`
	Voice    string        `json:"voice"`
	Language string        `json:"language"`
	Question string        `json:"question"`
	Labels   []string      `json:"labels"`
}

type studioInput struct {
	Text string `json:"text"`
	Data []byte `json:"data"`
}

func (item studioInput) media() model.Capability {
	if len(item.Data) == 0 {
		return ""
	}
	switch http.DetectContentType(item.Data) {
	case "image/png", "image/jpeg", "image/webp":
		return model.CapabilityVision
	case "audio/wave", "audio/wav":
		return model.CapabilityAudio
	default:
		return "unknown"
	}
}

func (req *studioRequest) validate(caps []model.Capability) error {
	supports := func(c model.Capability) bool { return slices.Contains(caps, c) }
	if len(req.Inputs) != 1 && !(req.Task == "compare" && len(req.Inputs) == 2) {
		return errors.New("Choose the inputs for this task.")
	}
	for _, input := range req.Inputs {
		if len(input.Data) > 10<<20 {
			return errors.New("Use a file up to 10 MB.")
		}
		if len(input.Text) > 64<<10 {
			return errors.New("Shorten the input text to 64 KB or less.")
		}
		if len(input.Data) == 0 && strings.TrimSpace(input.Text) == "" {
			return errors.New("Add text or a file first.")
		}
		media := input.media()
		if media == "unknown" {
			return errors.New("Choose a PNG, JPEG, WebP or WAV file.")
		}
		if media != "" && !supports(media) {
			return errors.New("This model doesn’t support the selected file.")
		}
	}
	input := req.Inputs[0]
	valid := false
	switch req.Task {
	case "vision":
		valid = supports(model.CapabilityCompletion) && input.media() == model.CapabilityVision && strings.TrimSpace(input.Text) != ""
	case "audio":
		valid = supports(model.CapabilityAudio) && input.media() == model.CapabilityAudio && !supports(model.CapabilityEmbedding) && !supports(model.CapabilityDecision)
		if len(req.Language) > 32 {
			return errors.New("Invalid language.")
		}
	case "speech":
		valid = supports(model.CapabilitySpeech) && len(input.Data) == 0
		if utf8.RuneCountInString(input.Text) > 4096 {
			return errors.New("Speech is limited to 4,096 characters.")
		}
		if len(req.Voice) > 256 {
			return errors.New("Invalid voice.")
		}
	case "compare":
		valid = supports(model.CapabilityEmbedding)
	case "decision":
		valid = supports(model.CapabilityDecision) && strings.TrimSpace(req.Question) != ""
		if len(req.Question) > 4096 {
			return errors.New("Shorten the question.")
		}
		if len(req.Labels) == 1 || len(req.Labels) > 12 {
			return errors.New("Add 2 to 12 choices, or leave them empty for yes or no.")
		}
		seen := map[string]bool{}
		for i, label := range req.Labels {
			label = strings.TrimSpace(label)
			if label == "" || len(label) > 256 || seen[label] {
				return errors.New("Each choice needs a different, non-empty name.")
			}
			req.Labels[i] = label
			seen[label] = true
		}
	}
	if !valid {
		return errors.New("This model or input doesn’t support the selected task.")
	}
	return nil
}

func (s *Server) studio(w http.ResponseWriter, r *http.Request) error {
	w.Header().Set("Cache-Control", "no-store")
	var req studioRequest
	if status := decodeModelRequest(w, r, &req, 29<<20); status != 0 {
		return invalidModelRequest(w, status)
	}
	name := model.ParseName(req.Model)
	if !name.IsValid() || strings.Contains(req.Model, "://") || req.Digest == "" {
		return desktopError(w, 400, "Choose an installed model.")
	}
	client := s.inferenceClient()
	ctx := r.Context()
	check, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	item, err := lookupInstalled(check, client, name)
	if err != nil {
		return desktopError(w, 502, "Couldn’t reach the local Ollama server.")
	}
	if item == nil || item.Digest != req.Digest {
		return desktopError(w, 409, "This model has changed. Refresh your installed models.")
	}
	if remoteTag(item) {
		return desktopError(w, 403, "Studio requires a local model.")
	}
	req.Model = item.Name
	caps := item.Capabilities
	if len(caps) == 0 {
		show, err := client.Show(check, &api.ShowRequest{Model: item.Name})
		if err != nil || show.RemoteHost != "" || show.RemoteModel != "" {
			return desktopError(w, 400, "Couldn’t verify this local model.")
		}
		caps = show.Capabilities
	}
	if err := req.validate(caps); err != nil {
		return desktopError(w, 400, err.Error())
	}
	var result any
	switch req.Task {
	case "vision":
		result, err = req.describe(ctx, client)
	case "compare":
		result, err = req.embed(ctx, client)
	case "decision":
		result, err = req.decide(ctx, client)
	case "speech", "audio":
		return req.audio(w, r)
	}
	if err != nil {
		return desktopError(w, 502, err.Error())
	}
	w.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w).Encode(result)
}

func (req *studioRequest) describe(ctx context.Context, client *api.Client) (any, error) {
	input := req.Inputs[0]
	prompt := &api.ChatRequest{Model: req.Model, Messages: []api.Message{{Role: "user", Content: input.Text, Images: []api.ImageData{input.Data}}}}
	var text strings.Builder
	var duration time.Duration
	err := client.Chat(ctx, prompt, func(response api.ChatResponse) error {
		if response.Done {
			duration = response.LoadDuration
		}
		_, err := text.WriteString(response.Message.Content)
		return err
	})
	if err != nil {
		return nil, err
	}
	if text.Len() == 0 {
		return nil, errors.New("The vision model returned no description.")
	}
	return map[string]any{"text": text.String(), "load_duration": duration}, nil
}

func (req *studioRequest) embed(ctx context.Context, client *api.Client) (any, error) {
	inputs := make([]any, 0, len(req.Inputs))
	for _, item := range req.Inputs {
		if len(item.Data) == 0 {
			inputs = append(inputs, item.Text)
			continue
		}
		key := "image"
		if item.media() == model.CapabilityAudio {
			key = "audio"
		}
		entry := map[string]any{key: item.Data}
		if item.Text != "" {
			entry["text"] = item.Text
		}
		inputs = append(inputs, entry)
	}
	result, err := client.Embed(ctx, &api.EmbedRequest{Model: req.Model, Input: inputs})
	if err != nil {
		return nil, err
	}
	if len(result.Embeddings) != len(inputs) {
		return nil, fmt.Errorf("expected %d embeddings, received %d", len(inputs), len(result.Embeddings))
	}
	return result, nil
}

func (req *studioRequest) decide(ctx context.Context, client *api.Client) (any, error) {
	input := req.Inputs[0]
	state, _ := json.Marshal(input.Text)
	instructions, _ := json.Marshal(req.Question)
	question := api.SystemOneQuestion{Type: "noul", Instructions: instructions}
	if len(req.Labels) > 0 {
		options := make(map[string]any, len(req.Labels))
		for _, label := range req.Labels {
			options[label] = nil
		}
		question.Type = "choice"
		question.Criteria, _ = json.Marshal(options)
	}
	questions := &api.SystemOneQuestions{}
	questions.Set("answer", question)
	task := &api.SystemOneRequest{Model: req.Model, State: state, Questions: questions}
	if len(input.Data) > 0 {
		task.Images = []api.ImageData{input.Data}
	}
	result, err := client.SystemOne(ctx, task)
	if err != nil {
		return nil, err
	}
	if result.Answers == nil {
		return nil, errors.New("No decision was returned.")
	}
	answer, ok := result.Answers.Get("answer")
	if !ok {
		return nil, errors.New("No decision was returned.")
	}
	return map[string]any{"answer": answer, "usage": result.Usage}, nil
}
