package middleware

import (
	"encoding/base64"
	"errors"
	"strings"

	"github.com/google/uuid"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/renderers"
)

// serve_batching.py uses the eight-image profile for non-PTN models.
// The size limit applies to the combined decoded payload before inference.
const (
	glimmerMaxImages = 8
	glimmerMaxMedia  = 20 << 20
)

// PrepareGlimmerContent follows schema admission, before name formatting.
// The private marker prevents a literal [img] in a text part from taking the
// place of a real attachment. It never appears in the final runner prompt.
func (w *ChatWriter) PrepareGlimmerContent(req *api.ChatRequest, r *renderers.GlimmerRenderer) bool {
	g := w.muse
	w.muse = nil
	if g == nil || len(g.parts) == 0 {
		return true
	}
	fail := func(code, message string) bool { w.GlimmerError(400, code, message); return false }
	remaining, count := glimmerMaxMedia, 0
	for i := range req.Messages {
		parts, ok := g.parts[i]
		if !ok {
			continue
		}
		m := &req.Messages[i]
		var content strings.Builder
		for _, v := range parts {
			part, _ := v.(map[string]any)
			kind, _ := part["type"].(string)
			_, video := part["video"]
			_, inputVideo := part["input_video"]
			_, videoURL := part["video_url"]
			_, imageURL := part["image_url"]
			switch {
			case video || inputVideo || videoURL || kind == "video" || kind == "video_url" || kind == "input_video":
				return fail("invalid_value", "Video input is not supported.")
			case imageURL || kind == "image_url":
				if count >= glimmerMaxImages {
					return fail("invalid_image", "At most 8 images are supported per conversation. Remove earlier image_url parts to send new ones.")
				}
				img, err := glimmerImage(part, remaining)
				if err != nil {
					return fail("invalid_image", err.Error())
				}
				m.Images = append(m.Images, img)
				count++
				remaining -= len(img)
				if r == nil {
					content.WriteString("[img]")
					continue
				}
				if r.ImageMarker == "" {
					r.ImageMarker = "\x00muse_image_" + uuid.NewString() + "\x00"
				}
				content.WriteString(r.ImageMarker)
			default:
				s, ok := part["text"].(string)
				if !ok || kind != "text" {
					return fail("invalid_value", "Expected a text part with a string or an inline image_url part.")
				}
				content.WriteString(s)
			}
		}
		m.Content = content.String()
	}
	return true
}

func glimmerImage(part map[string]any, remaining int) (api.ImageData, error) {
	_, hasImage := part["image_url"]
	if len(part) != 2 || !hasImage || part["type"] != "image_url" {
		return nil, errors.New("image_url parts must contain only type and image_url.")
	}
	image, _ := part["image_url"].(map[string]any)
	raw, found := image["url"]
	if len(image) != 1 || !found {
		return nil, errors.New("image_url must be an object containing only url.")
	}
	url, ok := raw.(string)
	if !ok {
		return nil, errors.New("image_url.url must be a data URL string.")
	}
	data, ok := strings.CutPrefix(url, "data:image/png;base64,")
	if !ok {
		data, ok = strings.CutPrefix(url, "data:image/jpeg;base64,")
	}
	if !ok {
		return nil, errors.New("image_url.url must be a base64 JPEG or PNG data URL.")
	}
	if data == "" {
		return nil, errors.New("Image data must not be empty.")
	}
	if len(data)%4 != 0 || strings.HasSuffix(data, "===") {
		return nil, errors.New("Image data is not valid base64.")
	}
	n := base64.StdEncoding.DecodedLen(len(data))
	if strings.HasSuffix(data, "=") {
		n--
	}
	if strings.HasSuffix(data, "==") {
		n--
	}
	if n > remaining {
		return nil, errors.New("Combined encoded media exceeds the 20 MiB (20971520-byte limit). Reduce the upload size or remove an attachment.")
	}
	// Go's decoder ignores line breaks whereas Python uses validate=True.
	if strings.ContainsAny(data, "\r\n") {
		return nil, errors.New("Image data is not valid base64.")
	}
	img, err := base64.StdEncoding.DecodeString(data)
	if err != nil {
		return nil, errors.New("Image data is not valid base64.")
	}
	return img, nil
}
