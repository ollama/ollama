package renderers

import "github.com/ollama/ollama/api"

// GlimmerArguments serializes arguments directly into the string used by
// Muse. Wrapping a deeply nested argument in the generic API envelope before
// encoding it both changes the maximum nesting level and loses object order.
func GlimmerArguments(args api.ToolCallFunctionArguments) (string, error) {
	raw, err := args.MarshalJSON()
	if err != nil {
		return "", err
	}
	return glimmerJSON(raw, false)
}

// RenderWithImages uses the same request options as Render. Image positions
// refer to attachment IDs in the input history, not literal tags in text.
func (r GlimmerRenderer) RenderWithImages(msgs []api.Message, tools []api.Tool, think *api.ThinkValue) (string, map[int][]int, error) {
	r.useImgTags = true
	r.imageOffsets = make(map[int][]int)
	prompt, err := r.Render(msgs, tools, think)
	return prompt, r.imageOffsets, err
}

// ValidateToolNames checks formatting collisions before scheduling a worker.
func (r *GlimmerRenderer) ValidateToolNames(tools []api.Tool) error {
	_, err := r.promptTools(tools)
	return err
}
