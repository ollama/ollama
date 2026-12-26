package gemma4

import (
	"bytes"
	"fmt"
	"image"
	"image/png"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx/mlxtest"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestParseMultimodalConfig(t *testing.T) {
	visionJSON := []byte(`{
		"image_token_id": 258880, "boi_token_id": 255999, "eoi_token_id": 258882,
		"vision_soft_tokens_per_image": 280,
		"vision_config": {"model_type": "gemma4_vision", "hidden_size": 1152,
			"num_hidden_layers": 27, "num_attention_heads": 16, "head_dim": 72,
			"patch_size": 16, "pooling_kernel_size": 3, "default_output_length": 280,
			"standardize": true, "rope_parameters": {"rope_theta": 100.0}},
		"text_config": {"hidden_size": 2816, "use_bidirectional_attention": "vision"}}`)

	mm, err := parseMultimodalConfig(visionJSON)
	if err != nil {
		t.Fatal(err)
	}
	if mm.VisionConfig == nil {
		t.Fatal("vision config not retained")
	}
	if mm.ImageTokenID != 258880 || mm.BOITokenID != 255999 || mm.EOITokenID != 258882 {
		t.Fatalf("token ids = %d/%d/%d", mm.ImageTokenID, mm.BOITokenID, mm.EOITokenID)
	}
	if mm.VisionConfig.RopeTheta != 100 || !mm.VisionConfig.Standardize {
		t.Fatalf("vision config = %+v", mm.VisionConfig)
	}
	if mm.VisionConfig.minSoftTokens != 0 {
		t.Fatalf("default budget set a minimum of %d", mm.VisionConfig.minSoftTokens)
	}

	for _, c := range []struct{ declared, want int32 }{{560, 560}, {1120, 1120}, {4096, 1120}} {
		hi, err := parseMultimodalConfig(bytes.Replace(visionJSON,
			[]byte(`"vision_soft_tokens_per_image": 280`),
			fmt.Appendf(nil, `"vision_soft_tokens_per_image": %d`, c.declared), 1))
		if err != nil {
			t.Fatal(err)
		}
		if got := hi.VisionConfig.minSoftTokens; got != c.want {
			t.Fatalf("declared %d: minimum = %d, want %d", c.declared, got, c.want)
		}
	}

	cfg, err := parseTextConfig(visionJSON)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.UseBidirectionalAttention != "vision" || !cfg.BidirectionalVisionAttention {
		t.Fatalf("use_bidirectional_attention = %q", cfg.UseBidirectionalAttention)
	}

	// The 12B unified family uses the encoder-free embedder.
	unified, err := parseMultimodalConfig([]byte(`{
		"image_token_id": 258880,
		"vision_config": {"model_type": "gemma4_unified_vision", "mm_embed_dim": 3840,
			"model_patch_size": 48, "num_soft_tokens": 280, "patch_size": 16,
			"pooling_kernel_size": 3, "rms_norm_eps": 1e-6}}`))
	if err != nil {
		t.Fatal(err)
	}
	uv := unified.VisionConfig
	if uv == nil || !uv.unified() {
		t.Fatal("unified vision config not retained")
	}
	if uv.PatchSize != 16 || uv.PoolingKernelSize != 3 {
		t.Fatalf("unified config = %+v", uv)
	}

	// An unknown vision architecture loads text-only.
	unknown, err := parseMultimodalConfig([]byte(`{
		"vision_config": {"model_type": "gemma5_vision"}}`))
	if err != nil {
		t.Fatal(err)
	}
	if unknown.VisionConfig != nil {
		t.Fatal("unknown vision config should be ignored")
	}

	textOnly, err := parseMultimodalConfig([]byte(`{"text_config": {"hidden_size": 640}}`))
	if err != nil {
		t.Fatal(err)
	}
	if textOnly.VisionConfig != nil {
		t.Fatal("text-only checkpoint grew a vision config")
	}
	if err := ValidateVisionSoftTokenBudget(280); err != nil {
		t.Fatal(err)
	}
	if err := ValidateVisionSoftTokenBudget(300); err == nil {
		t.Fatal("budget 300 accepted")
	}
}

func visionTestModel() *Model {
	return &Model{
		TextConfig: &TextConfig{BidirectionalVisionAttention: true},
		MM:         multimodalConfig{ImageTokenID: 258880, BOITokenID: 255999, EOITokenID: 258882},
	}
}

func mediaItemAt(pos int, softTokens int32) batch.MediaItem {
	return batch.MediaItem{
		Pos:    pos,
		Opaque: preparedImage{geom: ImageGeometry{NumSoftTokens: softTokens}},
	}
}

func TestBuildMasks(t *testing.T) {
	m := visionTestModel()

	// Soft run [3, 7): boi at 2, eoi at 7.
	item := mediaItemAt(2, 4)
	chunk := func(off, qLen int32) *batch.Batch {
		return &batch.Batch{
			SeqOffsets:   []int32{off},
			SeqQueryLens: []int32{qLen},
			Media:        []batch.MediaItem{item},
		}
	}

	sliding, full := m.buildMasks(&batch.Batch{SeqOffsets: []int32{0}, SeqQueryLens: []int32{8}})
	if !sliding.IsCausal() || !full.IsCausal() {
		t.Fatal("text-only batch left the causal fast path")
	}

	sliding, full = m.buildMasks(chunk(0, 8))
	if sliding.IsCausal() {
		t.Fatal("intersecting run did not relax the sliding mask")
	}
	if !full.IsCausal() {
		t.Fatal("full-attention mask relaxed under \"vision\" semantics")
	}

	// A decode step past the run keeps both masks on the fast path.
	sliding, full = m.buildMasks(chunk(20, 1))
	if !sliding.IsCausal() || !full.IsCausal() {
		t.Fatal("non-intersecting item left the causal fast path")
	}

	m.BidirectionalVisionAttention = false
	sliding, full = m.buildMasks(chunk(0, 8))
	if !sliding.IsCausal() || !full.IsCausal() {
		t.Fatal("causal-only config relaxed a mask")
	}
}

func TestScatterMedia(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := visionTestModel()
		m.HiddenSize = 4

		features := mlx.FromValues([]float32{
			1, 1, 1, 1,
			2, 2, 2, 2,
			3, 3, 3, 3,
			4, 4, 4, 4,
		}, 4, 4)
		item := mediaItemAt(1, 4) // soft run [2, 6)
		item.Features = features

		// Split evaluation: first chunk covers [0, 4) — soft rows 2, 3 — and the
		// resumed chunk [4, 8) covers rows 4, 5 with feature rows sliced by
		// overlap.
		rowVal := func(h *mlx.Array, row int) float32 {
			vals := h.Slice(mlx.Slice(0, 1), mlx.Slice(row, row+1), mlx.Slice()).AsType(mlx.DTypeFloat32)
			mlx.Eval(vals)
			return vals.Floats()[0]
		}

		first := m.scatterMedia(mlx.Zeros(mlx.DTypeFloat32, 1, 4, 4), &batch.Batch{
			SeqOffsets:   []int32{0},
			SeqQueryLens: []int32{4},
			Media:        []batch.MediaItem{item},
		})
		for row, want := range []float32{0, 0, 1, 2} {
			if got := rowVal(first, row); got != want {
				t.Fatalf("first chunk row %d = %v, want %v", row, got, want)
			}
		}

		resumed := m.scatterMedia(mlx.Zeros(mlx.DTypeFloat32, 1, 4, 4), &batch.Batch{
			SeqOffsets:   []int32{4},
			SeqQueryLens: []int32{4},
			Media:        []batch.MediaItem{item},
		})
		for row, want := range []float32{3, 4, 0, 0} {
			if got := rowVal(resumed, row); got != want {
				t.Fatalf("resumed chunk row %d = %v, want %v", row, got, want)
			}
		}

		// Featureless items (decode) scatter nothing.
		item.Features = nil
		decode := m.scatterMedia(mlx.Zeros(mlx.DTypeFloat32, 1, 1, 4), &batch.Batch{
			SeqOffsets:   []int32{7},
			SeqQueryLens: []int32{1},
			Media:        []batch.MediaItem{item},
		})
		if got := rowVal(decode, 0); got != 0 {
			t.Fatalf("featureless scatter wrote %v", got)
		}
	})
}

func TestPrepareMediaExpansion(t *testing.T) {
	m := visionTestModel()
	m.Vision = &VisionConfig{
		ModelType:             "gemma4_vision",
		HiddenSize:            768,
		NumHiddenLayers:       16,
		PatchSize:             16,
		PoolingKernelSize:     3,
		RMSNormEps:            1e-6,
		positionEmbeddingSize: 10240,
	}
	m.VisionTower = &VisionTower{}

	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 96, 96))); err != nil {
		t.Fatal(err)
	}

	prepared, err := m.PrepareMedia([]model.Segment{
		{Tokens: []int32{9}},
		{Kind: "image", Data: buf.Bytes()},
	})
	if err != nil {
		t.Fatal(err)
	}

	// 96x96 selects 70 and rounds up to 432x432: 27x27 patches, 81 soft tokens,
	// spliced after the one-token text run.
	wantSoft := 81
	if len(prepared.Tokens) != 1+wantSoft+2 || prepared.Tokens[0] != 9 {
		t.Fatalf("stream length = %d, want %d", len(prepared.Tokens), 1+wantSoft+2)
	}
	if len(prepared.Items) != 1 {
		t.Fatalf("items = %d, want 1", len(prepared.Items))
	}
	item := prepared.Items[0]
	if item.Range != [2]int{1, 1 + wantSoft + 2} || item.Source != 1 {
		t.Fatalf("item range = %v source = %d", item.Range, item.Source)
	}
	exp := prepared.Tokens[item.Range[0]:item.Range[1]]
	if exp[0] != m.MM.BOITokenID || exp[len(exp)-1] != m.MM.EOITokenID {
		t.Fatal("expansion not wrapped in boi/eoi")
	}
	for _, tok := range exp[1 : len(exp)-1] {
		if tok != m.MM.ImageTokenID {
			t.Fatalf("soft token = %d", tok)
		}
	}
	if item.Dims[0] != 27*27 || item.Dims[1] != 16*16*3 {
		t.Fatalf("dims = %v", item.Dims)
	}
	if len(item.MediaData) != item.Dims[0]*item.Dims[1] {
		t.Fatalf("media data length = %d", len(item.MediaData))
	}
	p := item.Opaque.(preparedImage)
	if p.geom.NumSoftTokens != int32(wantSoft) || len(p.positions) != 2*27*27 {
		t.Fatalf("geometry = %+v, positions = %d", p.geom, len(p.positions))
	}

	if _, err := m.PrepareMedia([]model.Segment{{Kind: "audio", Data: []byte{1}}}); err == nil {
		t.Fatal("audio accepted")
	}
	if _, err := m.PrepareMedia([]model.Segment{{Kind: "image"}}); err == nil {
		t.Fatal("image with no data accepted")
	}
	m.VisionTower = nil
	if _, err := m.PrepareMedia([]model.Segment{{Kind: "image", Data: buf.Bytes()}}); err == nil {
		t.Fatal("towerless model accepted an image")
	}
}

func TestPrepareMediaDynamicImages(t *testing.T) {
	var small, document bytes.Buffer
	if err := png.Encode(&small, image.NewRGBA(image.Rect(0, 0, 320, 240))); err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(&document, image.NewRGBA(image.Rect(0, 0, 1800, 1400))); err != nil {
		t.Fatal(err)
	}
	for _, kind := range []string{"gemma4_vision", "gemma4_unified_vision"} {
		t.Run(kind, func(t *testing.T) {
			// Old fixed-budget metadata must not pin either image to 280.
			mm, err := parseMultimodalConfig([]byte(`{
				"vision_soft_tokens_per_image":280,
				"vision_config":{"model_type":"` + kind + `",
				"default_output_length":280,"num_soft_tokens":280}}`))
			if err != nil {
				t.Fatal(err)
			}
			m := visionTestModel()
			m.Vision = mm.VisionConfig
			m.Vision.positionEmbeddingSize = 10240
			patch, pool := 16, 3
			if m.Vision.unified() {
				m.UnifiedEmbedder = &UnifiedVisionEmbedder{}
				patch, pool = 48, 1
			} else {
				m.Vision.HiddenSize = 768
				m.Vision.NumHiddenLayers = 16
				m.VisionTower = &VisionTower{}
			}

			segments := []model.Segment{
				{Tokens: []int32{9}},
				{Kind: "image", Data: small.Bytes()},
				{Tokens: []int32{10, 11}},
				{Kind: "image", Data: document.Bytes()},
			}
			prepared, err := m.PrepareMedia(segments)
			if err != nil {
				t.Fatal(err)
			}
			type expectedImage struct{ start, end, w, h, soft int }
			want := []expectedImage{
				{1, 66, 432, 336, 63},
				{68, 1143, 1776, 1392, 1073},
			}
			if !m.Vision.unified() {
				want[0] = expectedImage{1, 83, 480, 384, 80}
				want[1].start, want[1].end = 85, 1160
			}
			if len(prepared.Items) != 2 || len(prepared.Tokens) != want[1].end {
				t.Fatalf("items = %d, tokens = %d", len(prepared.Items), len(prepared.Tokens))
			}
			for i, want := range want {
				item := prepared.Items[i]
				if item.Range != [2]int{want.start, want.end} || item.Source != 2*i+1 {
					t.Fatalf("item %d: range = %v, source = %d", i, item.Range, item.Source)
				}
				p := item.Opaque.(preparedImage)
				wantGeom := ImageGeometry{PatchesW: int32(want.w / patch), PatchesH: int32(want.h / patch), NumSoftTokens: int32(want.soft)}
				if p.geom != wantGeom || len(p.positions) != 2*want.soft*pool*pool {
					t.Fatalf("item %d: geometry = %+v, positions = %d", i, p.geom, len(p.positions))
				}
				if !slices.Equal(item.Dims, []int{want.soft * pool * pool, patch * patch * 3}) || len(item.MediaData) != want.w*want.h*3 {
					t.Fatalf("item %d: dims = %v, pixels = %d", i, item.Dims, len(item.MediaData))
				}
				if prepared.Tokens[want.start] != m.MM.BOITokenID || prepared.Tokens[want.end-1] != m.MM.EOITokenID {
					t.Fatalf("item %d: missing image delimiters", i)
				}
				for _, token := range prepared.Tokens[want.start+1 : want.end-1] {
					if token != m.MM.ImageTokenID {
						t.Fatalf("item %d: soft token = %d", i, token)
					}
				}
			}

			// Preparing the same image again in a continuation retains its
			// representation, independently of the other image or text.
			repeated, err := m.PrepareMedia(append(segments[:2:2], model.Segment{Tokens: []int32{12}}))
			if err != nil {
				t.Fatal(err)
			}
			a, b := prepared.Items[0], repeated.Items[0]
			pa, pb := a.Opaque.(preparedImage), b.Opaque.(preparedImage)
			if pa.geom != pb.geom || !slices.Equal(pa.positions, pb.positions) || !slices.Equal(a.Dims, b.Dims) || !slices.Equal(a.MediaData, b.MediaData) {
				t.Fatal("repeated image changed representation")
			}
			m.Vision.positionEmbeddingSize = 1
			if _, err := m.PrepareMedia(segments); err == nil {
				t.Fatal("out-of-bounds position grid accepted")
			}
		})
	}
}
