//go:build windows || darwin

package ui

import (
	"bytes"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"

	"github.com/ollama/ollama/envconfig"
)

// Audio uses the engine's compatibility endpoints. Build a fresh request with
// a fixed path and anonymous filename, without any desktop cookies or paths.
func (req *studioRequest) audio(w http.ResponseWriter, r *http.Request) error {
	var body bytes.Buffer
	path, contentType := "/v1/audio/speech", "application/json"
	input := req.Inputs[0]
	if req.Task == "speech" {
		if err := json.NewEncoder(&body).Encode(map[string]string{"model": req.Model, "input": input.Text, "voice": req.Voice, "response_format": "wav"}); err != nil {
			return err
		}
	} else {
		path = "/v1/audio/transcriptions"
		form := multipart.NewWriter(&body)
		contentType = form.FormDataContentType()
		fields := map[string]string{"model": req.Model, "response_format": "json"}
		if req.Language != "" {
			fields["to_language"] = req.Language
			path = "/v1/audio/translations"
		}
		for name, value := range fields {
			if err := form.WriteField(name, value); err != nil {
				return err
			}
		}
		file, err := form.CreateFormFile("file", "input.wav")
		if err != nil {
			return err
		}
		if _, err = file.Write(input.Data); err != nil {
			return err
		}
		if err := form.Close(); err != nil {
			return err
		}
	}
	target := envconfig.ConnectableHost().JoinPath(path)
	call, err := http.NewRequestWithContext(r.Context(), http.MethodPost, target.String(), &body)
	if err != nil {
		return err
	}
	call.Header.Set("Content-Type", contentType)
	client := userAgentHTTPClient(0)
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	response, err := client.Do(call)
	if err != nil {
		return desktopError(w, 502, "Couldn’t reach the local audio service.")
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		var result struct {
			Error struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		_ = json.NewDecoder(io.LimitReader(response.Body, 65536)).Decode(&result)
		message := result.Error.Message
		if message == "" {
			message = "This Ollama server doesn’t support the audio request. Check the model and engine version."
		}
		return desktopError(w, 502, message)
	}
	if req.Task == "audio" {
		var output struct {
			Text string `json:"text"`
		}
		if err := json.NewDecoder(response.Body).Decode(&output); err != nil {
			return desktopError(w, 502, "Couldn’t read this transcript.")
		}
		w.Header().Set("Content-Type", "application/json")
		return json.NewEncoder(w).Encode(output)
	}
	w.Header().Set("Content-Type", "audio/wav")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	if _, err := io.Copy(w, response.Body); err != nil {
		// An interrupted stream isn't a usable recording.
		panic(http.ErrAbortHandler)
	}
	return nil
}
