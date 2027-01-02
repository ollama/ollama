package renderers

import (
	"fmt"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

type Renderer interface {
	Thinking() *model.Thinking
	Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error)
	LeadingBOS() string
}

type (
	RendererConstructor func() Renderer
	RendererRegistry    struct {
		renderers map[string]RendererConstructor
	}
)

// RenderImgTags is a global flag that tells renderers to use [img] tags
// for images. This is set by the Ollama server package on init, or left as
// false for other environments where renderers are used
var RenderImgTags bool

func (r *RendererRegistry) Register(name string, renderer RendererConstructor) {
	r.renderers[name] = renderer
}

var registry = RendererRegistry{
	renderers: make(map[string]RendererConstructor),
}

func Register(name string, renderer RendererConstructor) {
	registry.Register(name, renderer)
}

func RenderWithRenderer(name string, msgs []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	renderer := rendererForName(name)
	if renderer == nil {
		return "", fmt.Errorf("unknown renderer %q", name)
	}
	return renderer.Render(msgs, tools, think)
}

func LeadingBOSForRenderer(name string) string {
	renderer := rendererForName(name)
	if renderer == nil {
		return ""
	}

	return renderer.LeadingBOS()
}

func rendererForName(name string) Renderer {
	if constructor, ok := registry.renderers[name]; ok {
		return constructor()
	}
	switch name {
	case "inkling2":
		return &inkling2Renderer{useImgTags: RenderImgTags}
	case "ripple":
		return &RippleRenderer{}
	case "qwen3-coder":
		renderer := &Qwen3CoderRenderer{}
		return renderer
	case "qwen3-vl-instruct":
		renderer := &Qwen3VLRenderer{isThinking: false, useImgTags: RenderImgTags}
		return renderer
	case "qwen3-vl-thinking":
		renderer := &Qwen3VLRenderer{isThinking: true, useImgTags: RenderImgTags}
		return renderer
	case "molmoweb2":
		return &Qwen35Renderer{variant: qwen35RendererMolmoWeb2, emitEmptyThinkOnNoThink: true, useImgTags: RenderImgTags}
	case "qwen3.5", "tev1":
		renderer := &Qwen35Renderer{isThinking: true, emitEmptyThinkOnNoThink: true, useImgTags: RenderImgTags}
		return renderer
	case "mimo-v2.6":
		return &mimoRenderer{useImgTags: RenderImgTags}
	case "qwen3.8", "d3":
		return newQwen38Renderer()
	case "qwen4":
		return &qwen4Renderer{useImgTags: RenderImgTags}
	case "ornith":
		return newOrnithRenderer()
	case "cogito":
		renderer := &CogitoRenderer{isThinking: true}
		return renderer
	case "deepseek3.1":
		renderer := &DeepSeek3Renderer{IsThinking: true}
		return renderer
	case "deepseek-v41":
		return &DeepSeekV41Renderer{}
	case "nemochonk":
		return &NemoChonkRenderer{}
	case "molmo3":
		return &Molmo3Renderer{useImgTags: RenderImgTags}
	case "olmo3":
		renderer := &Olmo3Renderer{UseExtendedSystemMessage: false}
		return renderer
	case "olmo3.1":
		renderer := &Olmo3Renderer{UseExtendedSystemMessage: true}
		return renderer
	case "olmo3-think":
		// Used for Olmo-3-7B-Think and Olmo-3.1-32B-Think (same template)
		renderer := &Olmo3ThinkRenderer{Variant: Olmo31Think}
		return renderer
	case "olmo3-32b-think":
		// Used for Olmo-3-32B-Think
		renderer := &Olmo3ThinkRenderer{Variant: Olmo3Think32B}
		return renderer
	case "nemotron-3-nano":
		return &Nemotron3NanoRenderer{}
	case "nemotron-3.5-nano":
		return &Nemotron3NanoRenderer{variant: nemotron35}
	case "nemotron-3.5-super":
		return &Nemotron3NanoRenderer{variant: nemotron35, imageLabels: true}
	case "nemotron-cascade-3":
		return &Nemotron3NanoRenderer{variant: nemotronCascade3}
	case "gemma4", "gemma4-small":
		return &Gemma4Renderer{useImgTags: RenderImgTags}
	case "gemma4-large":
		return &Gemma4Renderer{useImgTags: RenderImgTags, emptyBlockOnNothink: true, transcribeThenTranslate: true}
	case "gemma4-nemotron":
		return &Gemma4Renderer{useImgTags: RenderImgTags, contentBeforeToolCalls: true}
	case "functiongemma":
		return &FunctionGemmaRenderer{}
	case "glm-5.3":
		return &glm53Renderer{}
	case "glm-5.3-flash":
		return &glm53Renderer{vision: true, imageTags: RenderImgTags}
	case "glm-4.7":
		return &GLM47Renderer{}
	case "flint":
		return &FlintRenderer{}
	case "glm-ocr":
		return &GlmOcrRenderer{useImgTags: RenderImgTags}
	case "lfm2":
		return &LFM2Renderer{IsThinking: false, useImgTags: RenderImgTags}
	case "lfm2-thinking":
		return &LFM2Renderer{IsThinking: true, useImgTags: RenderImgTags}
	case "lfm3":
		return &LFM3Renderer{useImgTags: RenderImgTags}
	case "lfm3-omni":
		return &LFM3Renderer{useImgTags: RenderImgTags, noThinking: true, speech: true}
	case "lfm3-audio":
		return &LFM3Renderer{useImgTags: RenderImgTags, audio: true, speech: true}
	case "laguna":
		return &LagunaRenderer{}
	case "poolside-v1":
		return &LagunaV8Renderer{}
	case "kolibri1":
		return &Kolibri1Renderer{}
	case "cohere":
		return &CohereRenderer{}
	case "glimmer":
		return &GlimmerRenderer{useImgTags: RenderImgTags}
	case "glimmer-1.5":
		return &GlimmerRenderer{useImgTags: RenderImgTags, v15: true}
	default:
		return nil
	}
}
