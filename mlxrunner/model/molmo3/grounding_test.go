package molmo3

import (
	"encoding/json"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
	modelmolmo3 "github.com/ollama/ollama/model/molmo3"

	"github.com/ollama/ollama/mlx/mlxtest"
)

// FP32 reference comparisons must not silently use Metal TF32 matmuls.
// MLX caches this option at first use, so set it before any test constructs graphs.
func TestMain(m *testing.M) {
	if err := os.Setenv("MLX_ENABLE_TF32", "0"); err != nil {
		panic(err)
	}
	os.Exit(m.Run())
}

// This oracle was captured from molmo3-hf bf3b580d0f694d3851553f3974f54bbe349ce2f8
// with PyTorch 2.15.0 eager attention and deterministic FP32 weights. No files,
// private checkpoint or Python runtime are needed to execute these tests.
const groundingFixtureConfig = `{"adapter_config":{"attention_bias":true,"attention_dropout":0.0,"head_dim":4,"hidden_act":"silu","hidden_size":8,"initializer_range":0.02,"intermediate_size":12,"mlp_bias":false,"model_type":"molmo3_adapter","num_attention_heads":2,"num_key_value_heads":2,"num_pooling_positions":9,"text_hidden_size":8,"vision_feature_layer":[1,0]},"architectures":["Molmo3ForConditionalGeneration"],"center_patch_id":24,"corresponding_patch_id":25,"dtype":"float32","frame_end_token_id":19,"frame_start_token_id":18,"image_col_id":14,"image_end_token_id":17,"image_low_res_id":13,"image_patch_id":12,"image_start_token_id":15,"initializer_range":0.02,"low_res_image_start_token_id":16,"mask_diffusion_steps":2,"model_type":"molmo3","patch_position_embedding_size":512,"point_loc_id":22,"point_patch_id":20,"point_query_dims":[4,2,1],"point_subpatch_id":21,"pointer_rope_theta":50000.0,"seg_mask_id":23,"subpatch_conv_kernel":3,"subpatch_hidden_size":4,"subpatch_location_size":4,"text_config":{"attention_bias":false,"attention_dropout":0.0,"head_dim":4,"hidden_act":"silu","hidden_size":8,"initializer_range":0.02,"intermediate_size":12,"max_position_embeddings":128,"model_type":"molmo3_text","num_attention_heads":2,"num_hidden_layers":2,"num_key_value_heads":1,"qk_norm_type":"qwen3","rms_norm_eps":1e-06,"rope_parameters":{"rope_theta":5000000.0,"rope_type":"default"},"tie_word_embeddings":false,"use_cache":true,"vocab_size":140},"tie_word_embeddings":false,"transformers_version":"5.2.0","use_cache":true,"vision_config":{"attention_bias":true,"attention_dropout":0.0,"head_dim":4,"hidden_act":"gelu_pytorch_tanh","hidden_size":8,"image_size":[28,28],"initializer_range":0.02,"intermediate_size":12,"layer_norm_eps":1e-06,"model_type":"molmo3_vision","num_attention_heads":2,"num_channels":3,"num_hidden_layers":2,"num_key_value_heads":2,"num_position_embeddings":4,"patch_size":14}}`

var groundingFixtureShapes = map[string][]int{
	"lm_head.weight":                                           {140, 8},
	"model.build_location_embeddings.weight":                   {16, 8},
	"model.build_subpatch_embeddings.bias":                     {8},
	"model.build_subpatch_embeddings.weight":                   {8, 4},
	"model.connector.image_pooling_2d.wk.bias":                 {8},
	"model.connector.image_pooling_2d.wk.weight":               {8, 16},
	"model.connector.image_pooling_2d.wq.bias":                 {8},
	"model.connector.image_pooling_2d.wq.weight":               {8, 16},
	"model.connector.image_pooling_2d.wv.bias":                 {8},
	"model.connector.image_pooling_2d.wv.weight":               {8, 16},
	"model.connector.image_projector.w1.weight":                {12, 8},
	"model.connector.image_projector.w2.weight":                {8, 12},
	"model.connector.image_projector.w3.weight":                {12, 8},
	"model.connector.positional_embeddings.bias":               {9, 16},
	"model.loc_q.bias":                                         {16},
	"model.loc_q.weight":                                       {16, 8},
	"model.mask_affinity.conv.bias":                            {128},
	"model.mask_affinity.conv.weight":                          {128, 16, 3, 3},
	"model.mask_q.bias":                                        {7},
	"model.mask_q.weight":                                      {7, 8},
	"model.patch_k.bias":                                       {4},
	"model.patch_k.weight":                                     {4, 8},
	"model.patch_q.bias":                                       {4},
	"model.patch_q.weight":                                     {4, 8},
	"model.subpatch_conv.conv.bias":                            {4},
	"model.subpatch_conv.conv.weight":                          {4, 4, 3, 3},
	"model.subpatch_conv.proj.bias":                            {4},
	"model.subpatch_conv.proj.weight":                          {4, 16, 1, 1},
	"model.subpatch_hidden.bias":                               {4},
	"model.subpatch_hidden.weight":                             {4, 16},
	"model.subpatch_loc_k.w_in1.weight":                        {16, 4},
	"model.subpatch_loc_k.w_in2.weight":                        {16, 8},
	"model.subpatch_loc_k.w_out.bias":                          {18},
	"model.subpatch_loc_k.w_out.weight":                        {18, 8},
	"model.subpatch_pos_embed.proj.bias":                       {16},
	"model.subpatch_pos_embed.proj.weight":                     {16, 1536},
	"model.subpatch_q.bias":                                    {2},
	"model.subpatch_q.weight":                                  {2, 8},
	"model.transformer.blocks.0.att_proj.weight":               {16, 8},
	"model.transformer.blocks.0.attn_norm.weight":              {8},
	"model.transformer.blocks.0.attn_out.weight":               {8, 8},
	"model.transformer.blocks.0.ff_norm.weight":                {8},
	"model.transformer.blocks.0.ff_out.weight":                 {8, 12},
	"model.transformer.blocks.0.ff_proj.weight":                {24, 8},
	"model.transformer.blocks.0.k_norm.weight":                 {4},
	"model.transformer.blocks.0.q_norm.weight":                 {4},
	"model.transformer.blocks.1.att_proj.weight":               {16, 8},
	"model.transformer.blocks.1.attn_norm.weight":              {8},
	"model.transformer.blocks.1.attn_out.weight":               {8, 8},
	"model.transformer.blocks.1.ff_norm.weight":                {8},
	"model.transformer.blocks.1.ff_out.weight":                 {8, 12},
	"model.transformer.blocks.1.ff_proj.weight":                {24, 8},
	"model.transformer.blocks.1.k_norm.weight":                 {4},
	"model.transformer.blocks.1.q_norm.weight":                 {4},
	"model.transformer.ln_f.weight":                            {8},
	"model.transformer.wte.embedding":                          {12, 8},
	"model.transformer.wte.new_embedding":                      {128, 8},
	"model.vit.patch_embedding.bias":                           {8},
	"model.vit.patch_embedding.weight":                         {8, 588},
	"model.vit.positional_embedding":                           {4, 8},
	"model.vit.transformer.resblocks.0.attention.wk.bias":      {8},
	"model.vit.transformer.resblocks.0.attention.wk.weight":    {8, 8},
	"model.vit.transformer.resblocks.0.attention.wo.bias":      {8},
	"model.vit.transformer.resblocks.0.attention.wo.weight":    {8, 8},
	"model.vit.transformer.resblocks.0.attention.wq.bias":      {8},
	"model.vit.transformer.resblocks.0.attention.wq.weight":    {8, 8},
	"model.vit.transformer.resblocks.0.attention.wv.bias":      {8},
	"model.vit.transformer.resblocks.0.attention.wv.weight":    {8, 8},
	"model.vit.transformer.resblocks.0.attention_norm.bias":    {8},
	"model.vit.transformer.resblocks.0.attention_norm.weight":  {8},
	"model.vit.transformer.resblocks.0.feed_forward.w1.bias":   {12},
	"model.vit.transformer.resblocks.0.feed_forward.w1.weight": {12, 8},
	"model.vit.transformer.resblocks.0.feed_forward.w2.bias":   {8},
	"model.vit.transformer.resblocks.0.feed_forward.w2.weight": {8, 12},
	"model.vit.transformer.resblocks.0.ffn_norm.bias":          {8},
	"model.vit.transformer.resblocks.0.ffn_norm.weight":        {8},
	"model.vit.transformer.resblocks.1.attention.wk.bias":      {8},
	"model.vit.transformer.resblocks.1.attention.wk.weight":    {8, 8},
	"model.vit.transformer.resblocks.1.attention.wo.bias":      {8},
	"model.vit.transformer.resblocks.1.attention.wo.weight":    {8, 8},
	"model.vit.transformer.resblocks.1.attention.wq.bias":      {8},
	"model.vit.transformer.resblocks.1.attention.wq.weight":    {8, 8},
	"model.vit.transformer.resblocks.1.attention.wv.bias":      {8},
	"model.vit.transformer.resblocks.1.attention.wv.weight":    {8, 8},
	"model.vit.transformer.resblocks.1.attention_norm.bias":    {8},
	"model.vit.transformer.resblocks.1.attention_norm.weight":  {8},
	"model.vit.transformer.resblocks.1.feed_forward.w1.bias":   {12},
	"model.vit.transformer.resblocks.1.feed_forward.w1.weight": {12, 8},
	"model.vit.transformer.resblocks.1.feed_forward.w2.bias":   {8},
	"model.vit.transformer.resblocks.1.feed_forward.w2.weight": {8, 12},
	"model.vit.transformer.resblocks.1.ffn_norm.bias":          {8},
	"model.vit.transformer.resblocks.1.ffn_norm.weight":        {8},
	"model.x_norm.weight":                                      {8},
}

func groundingFixtureWeights() map[string]*mlx.Array {
	tensors := make(map[string]*mlx.Array)
	for name, shape := range groundingFixtureShapes {
		n, offset := 1, 0
		for _, d := range shape {
			n *= d
		}
		for _, b := range []byte(name) {
			offset += int(b)
		}
		offset %= 19
		values := make([]float32, n)
		for i := range values {
			values[i] = float32((i*7+offset)%19-9) / 32
			if strings.HasSuffix(name, "weight") && (strings.Contains(name, "norm") || strings.Contains(name, "ln_f")) {
				values[i] = 1 + values[i]/4
			}
			if name == "model.patch_q.bias" {
				values[i] = 3
			}
			if name == "model.patch_k.bias" {
				values[i] = 2
			}
		}
		tensors[name] = mlx.FromValues(values, shape...)
	}
	return tensors
}

func groundingFixtureItem() *model.PreparedItem {
	pixels := make([]float32, 2*4*588)
	for i := range pixels {
		pixels[i] = float32(i % 256)
	}
	return &model.PreparedItem{Range: [2]int{1, 8}, Dims: []int{2, 4, 588}, MediaData: pixels, Opaque: imageForwardState{
		originalWidth: 8, originalHeight: 6, mapping: []int32{4, 5, 6, 7}, mappingShape: [2]int{2, 2}, numGlobalTokens: 1,
		length: 7, spans: []imageFeatureSpan{{start: 1, count: 1}, {start: 4, count: 1, featureStart: 1}},
		tokenPooling: []int32{0, 1, 2, 3, 7, 4, 6, -1}, tokenPoolingShape: [2]int{2, 4},
		patchPosIDs: []int32{0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1}, patchPosShape: [3]int{2, 4, 3},
	}}
}

func groundingFixtureTokenizer(t *mlxtest.T) *tokenizer.Tokenizer {
	t.Helper()
	tok, err := tokenizer.LoadFromBytes([]byte(`{"model":{"type":"BPE","vocab":{"a":0,"<points coords=\"":3," 0\">target</points>":4,"<seg coords=\"":5,"\">object</seg>":6},"merges":[]},"added_tokens":[{"id":20,"content":"<|POINT_PATCH|>","special":true},{"id":21,"content":"<|POINT_SUBPATCH|>","special":true},{"id":22,"content":"<|POINT_LOC|>","special":true},{"id":23,"content":"<|SEG_MASK|>","special":true}]}`))
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func groundingCloseCaches(caches []cache.Cache) {
	for _, c := range caches {
		c.Free()
	}
}

func groundingCheckFloats(t *mlxtest.T, name string, got, want []float32, tolerance float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length=%d, want %d", name, len(got), len(want))
	}
	for i, v := range got {
		if math.IsNaN(float64(v)) || math.Abs(float64(v-want[i])) > tolerance {
			t.Fatalf("%s[%d]=%.9g, want %.9g (tol %g)", name, i, v, want[i], tolerance)
		}
	}
}

func TestGroundingPointReferenceTrajectory(t *testing.T) {
	loaded, err := newModel(testModelRoot(t, groundingFixtureConfig))
	if err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := loaded.(*Model)
		if err := m.LoadWeights(groundingFixtureWeights()); err != nil {
			t.Fatal(err)
		}
		tokens := []int32{1, 16, 13, 17, 15, 12, 14, 17, 2}
		item := groundingFixtureItem()
		g, err := m.newGrounding(tokens, []*model.PreparedItem{item})
		if err != nil {
			t.Fatalf("create image grounding: %v", err)
		}
		defer g.Close()
		caches := m.NewCaches()
		defer groundingCloseCaches(caches)
		features := g.EncodeMedia(item, mlx.FromValues(item.MediaData, item.Dims...))
		item.MediaData = nil // Encoding must not rely on a retained pixel buffer.
		b := &batch.Batch{InputIDs: mlx.FromValues(tokens, 1, len(tokens)), SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(len(tokens))}, Media: []batch.MediaItem{{Pos: 1, Features: features, Opaque: item.Opaque}}}
		hidden, _ := g.Forward(b, cache.Layers(caches))
		if err := g.CapturePrefill(b, hidden); err != nil {
			t.Fatal(err)
		}
		if _, err := g.Logits(2, hidden.Slice(mlx.Slice(), mlx.Slice(8, 9), mlx.Slice())); err != nil {
			t.Fatal(err)
		}
		expected := [][]float32{
			{0.312701285, -0.115422383, -0.118180782, -0.0585624203, -0.458405703, 0.266791463, -0.141133904, 0.247012407},
			{0.291238308, -0.130879939, -0.135161251, -0.122934572, -0.46384418, 0.279647052, -0.167130843, 0.245547563},
			{0.222168773, 0.242891327, -0.137918562, -0.0538792796, -0.214393705, -0.336621583, 0.193916187, -0.141311377},
			{0.0609715655, 0.208234817, 0.0640245304, 0.154098332, -0.0133375581, 0.208217725, -0.172321036, -0.483572662},
		}
		defer func() {
			m.tok = groundingFixtureTokenizer(t)
			content, err := g.Document([]int32{3, 20, 21, 22, 4}, false)
			if err != nil {
				t.Fatal(err)
			}
			var doc modelmolmo3.Document
			if err := json.Unmarshal([]byte(content), &doc); err != nil {
				t.Fatal(err)
			}
			if doc.Text != `<points id="1">target</points>` || len(doc.MultiModal) != 1 {
				t.Fatalf("point document=%s", content)
			}
			if !slices.Equal(g.points, []modelmolmo3.GroundingPoint{{Patch: 1, Subpatch: 1, Location: 1}}) {
				t.Errorf("selected points = %v", g.points)
			}
			if g.noPoint == nil || math.Abs(*g.noPoint-5.377467459766194e-05) > 2e-7 {
				t.Errorf("no-point probability = %v", g.noPoint)
			}
		}()
		for i, token := range []int32{20, 21, 22, 1} {
			b = &batch.Batch{InputIDs: mlx.FromValues([]int32{token}, 1, 1), SeqOffsets: []int32{int32(9 + i)}, SeqQueryLens: []int32{1}}
			hidden, _ = g.Forward(b, cache.Layers(caches))
			logits, err := g.Logits(token, hidden)
			if err != nil {
				t.Fatal(err)
			}
			groundingCheckFloats(t, "feedback trajectory", hidden.Floats(), expected[i], 2e-5)
			values := logits.Floats()
			if !math.IsInf(float64(values[24]), -1) || !math.IsInf(float64(values[25]), -1) {
				t.Fatal("unsupported patch types were enabled")
			}
			if token == 21 && values[22] != 100000 {
				t.Fatalf("location successor=%g", values[22])
			}
		}
	})
}

func TestGroundingMaskReferenceScores(t *testing.T) {
	loaded, err := newModel(testModelRoot(t, groundingFixtureConfig))
	if err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := loaded.(*Model)
		if err := m.LoadWeights(groundingFixtureWeights()); err != nil {
			t.Fatal(err)
		}
		tokens := []int32{1, 16, 13, 17, 15, 12, 14, 17, 2}
		item := groundingFixtureItem()
		g, err := m.newGrounding(tokens, []*model.PreparedItem{item})
		if err != nil {
			t.Fatal(err)
		}
		defer g.Close()
		caches := m.NewCaches()
		defer groundingCloseCaches(caches)
		features := g.EncodeMedia(item, mlx.FromValues(item.MediaData, item.Dims...))
		item.MediaData = nil
		b := &batch.Batch{InputIDs: mlx.FromValues(tokens, 1, 9), SeqOffsets: []int32{0}, SeqQueryLens: []int32{9}, Media: []batch.MediaItem{{Pos: 1, Features: features, Opaque: item.Opaque}}}
		g.Forward(b, cache.Layers(caches))
		for i, token := range []int32{20, 23, 1} {
			b = &batch.Batch{InputIDs: mlx.FromValues([]int32{token}, 1, 1), SeqOffsets: []int32{int32(9 + i)}, SeqQueryLens: []int32{1}}
			hidden, _ := g.Forward(b, cache.Layers(caches))
			if _, err := g.Logits(token, hidden); err != nil {
				t.Fatalf("mask token %d: %v", token, err)
			}
		}
		m.tok = groundingFixtureTokenizer(t)
		content, err := g.Document([]int32{5, 20, 23, 6}, false)
		if err != nil {
			t.Fatal(err)
		}
		var doc modelmolmo3.Document
		if err := json.Unmarshal([]byte(content), &doc); err != nil {
			t.Fatal(err)
		}
		if doc.Text != `<seg id="1">object</seg>` || len(doc.MultiModal) != 1 || doc.MultiModal[0]["type"] != "segmentation" {
			t.Fatalf("mask document=%s", content)
		}
		if len(g.masks) != 1 || !slices.Equal(g.maskAnchors, []int{1}) {
			t.Fatalf("masks=%d anchors=%v", len(g.masks), g.maskAnchors)
		}
		groundingCheckFloats(t, "mask scores", g.masks[0].Floats(), []float32{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0.232818812, 0.226573735, 0.213691577, 0.263846457, 0.258872986, 0.2474114, 0.242786229, 0.263679147, 0.252700359, 0.231400684, 0.258436054, 0.247738734, 0.266807526, 0.251666844, 0.250167698, 0.26028505, 0.243417218, 0.234367549, 0.244503155, 0.206458241, 0.270419061, 0.257060587, 0.24481827, 0.278720915, 0.245673954, 0.234973222, 0.269238412, 0.157624424, 0.267873794, 0.250189424, 0.256665796, 0.249700844, 0.249381527, 0.229130328, 0.255045205, 0.301133186, 0.265225649, 0.255016565, 0.240792558, 0.262251467, 0.24220866, 0.23849757, 0.2641325, 0.236833751, 0.268602461, 0.264288664, 0.235728979, 0.262373537, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}, 2e-5)
	})
}

func TestGroundingMaskQueryBF16Reference(t *testing.T) {
	loaded, err := newModel(testModelRoot(t, groundingFixtureConfig))
	if err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := loaded.(*Model)
		weights := groundingFixtureWeights()
		for name, w := range weights {
			weights[name] = w.AsType(mlx.DTypeBFloat16)
		}
		if err := m.LoadWeights(weights); err != nil {
			t.Fatal(err)
		}
		g := &Grounding{model: m, patch: 1, positions: []int32{0, 137}, pooling: []int32{0, 1, 2, 3, 7, 4, 6, -1}, working: &groundingTensors{
			patchK: mlx.FromValues([]float32{-.40234375, .921875, -.7109375, .2109375, .53125, -.61328125, .8046875, .349609375}, 2, 4).AsType(mlx.DTypeBFloat16),
			valid:  mlx.FromValues([]float32{1, 1, 1, 1, 1, 1, 1, 1}, 2, 4), subpatchK: mlx.Zeros(mlx.DTypeBFloat16, 2, 4, 2), locK: mlx.Zeros(mlx.DTypeBFloat16, 2, 4, 16, 1), diffusion: mlx.Zeros(mlx.DTypeBFloat16, 2, 8, 8, 8),
		}}
		h := mlx.FromValues([]float32{.3, -.7, .11, 1.3, -.2, .9, .51, -1.1}, 1, 1, 8).AsType(mlx.DTypeBFloat16)
		got := g.maskScores(h).Floats()
		want := make([]float32, 128)
		for i := range want {
			if i < 64 {
				want[i] = .4171455204486847
			} else {
				want[i] = .5132282376289368
			}
		}
		groundingCheckFloats(t, "BF16 query cast before RoPE", got, want, 1e-6)
	})
}

func TestGroundingDiffusionRepeatedInvalidReference(t *testing.T) {
	loaded, err := newModel(testModelRoot(t, groundingFixtureConfig))
	if err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		weights := make([]float32, 2*8*8*8)
		for i := range weights {
			weights[i] = float32((i*13)%101-50) / 64
		}
		scores := make([]float32, 3*4*16)
		for i := range scores {
			scores[i] = float32(i*3-137) / 128
		}
		g := &Grounding{model: loaded.(*Model), pooling: []int32{7, 1, -1, 7, 2, 6, 1, -1, 3, 0, 5, 4}, working: &groundingTensors{diffusion: mlx.FromValues(weights, 2, 8, 8, 8)}}
		groundingCheckFloats(t, "nonidentity repeated/invalid diffusion", g.diffuse(mlx.FromValues(scores, 3, 4, 16)).Floats(), []float32{-0.0907354355, 0.298468709, -0.291942358, 0.0388144217, 0.185313389, 0.169754416, 0.204123914, 0.190270305, 0.282694519, 0.248399258, 0.275929302, 0.296495646, 0.414102852, 0.342703104, 0.390512377, 0.437617421, 1.17647231, 1.18817031, 1.22083485, 1.23175597, 1.3093152, 1.27697885, 1.32933509, 1.32933557, 1.41089666, 1.36182714, 1.40229344, 1.42538738, 1.21115088, 1.45457745, 1.40561581, 1.48271966, -0.3203125, -0.296875, -0.2734375, -0.25, -0.2265625, -0.203125, -0.1796875, -0.15625, -0.1328125, -0.109375, -0.0859375, -0.0625, -0.0390625, -0.015625, 0.0078125, 0.03125, -0.0907354355, 0.298468709, -0.291942358, 0.0388144217, 0.185313389, 0.169754416, 0.204123914, 0.190270305, 0.282694519, 0.248399258, 0.275929302, 0.296495646, 0.414102852, 0.342703104, 0.390512377, 0.437617421, 0.0946255028, 0.432667941, 0.757686973, 0.634378076, 0.556921542, 0.57995981, 0.584988177, 0.219981432, 0.636440933, 0.666039586, 0.650858343, 0.349660337, 0.717833221, 0.728109777, 0.738247693, 0.471592784, 0.128978491, 0.505215824, 0.903791845, 1.37989068, 0.951588631, 0.963449001, 0.990100265, 0.988557756, 1.00967062, 1.03637695, 1.0284009, 1.05627823, 1.10055971, 1.11284959, 1.1244055, 1.11875033, 1.17647231, 1.18817031, 1.22083485, 1.23175597, 1.3093152, 1.27697885, 1.32933509, 1.32933557, 1.41089666, 1.36182714, 1.40229344, 1.42538738, 1.21115088, 1.45457745, 1.40561581, 1.48271966, 1.5546875, 1.578125, 1.6015625, 1.625, 1.6484375, 1.671875, 1.6953125, 1.71875, 1.7421875, 1.765625, 1.7890625, 1.8125, 1.8359375, 1.859375, 1.8828125, 1.90625, 1.84797871, 2.01223397, 1.98697186, 2.12717152, 1.79859328, 2.04126072, 2.06130409, 2.11484265, 1.83887672, 2.13083792, 2.15372157, 2.20976663, 1.89575911, 2.24503231, 2.25612211, 2.29903626, 2.3024528, 2.33610868, 2.37297201, 2.47918582, 2.42402458, 2.44372296, 2.47492576, 2.52337694, 2.50242639, 2.53468323, 2.54675698, 2.57705402, 2.57145452, 2.29414988, 2.74373269, 2.16868353, 2.62733006, 2.70991468, 2.71314478, 2.74740767, 2.72277927, 2.77607203, 2.799088, 2.82961392, 2.80865693, 2.84893155, 2.89904666, 2.9140954, 2.65885735, 3.28679609, 3.00490665, 3.62413979, 3.04087687, 3.08482409, 3.11146331, 3.07813835, 3.13935637, 3.19378138, 3.21893215, 3.1591897, 3.22309279, 3.27029991, 3.30534387, 3.37012792, 3.55943894, 3.27239633, 2.94747972, 3.57612586}, 2e-6)
	})
}

func TestGroundingMultipleImagesChunkedReference(t *testing.T) {
	loaded, err := newModel(testModelRoot(t, groundingFixtureConfig))
	if err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := loaded.(*Model)
		if err := m.LoadWeights(groundingFixtureWeights()); err != nil {
			t.Fatal(err)
		}
		tokens := []int32{1, 16, 13, 17, 15, 12, 14, 17, 2, 16, 13, 17, 15, 12, 14, 17, 2}
		first, second := groundingFixtureItem(), groundingFixtureItem()
		second.Range = [2]int{9, 16}
		for i := range second.MediaData {
			second.MediaData[i] = float32((i + 97) % 256)
		}
		g, err := m.newGrounding(tokens, []*model.PreparedItem{first, second})
		if err != nil {
			t.Fatal(err)
		}
		defer g.Close()
		caches := m.NewCaches()
		defer groundingCloseCaches(caches)
		for i, item := range []*model.PreparedItem{first, second} {
			mlx.Scoped(func() {
				features := g.EncodeMedia(item, mlx.FromValues(item.MediaData, item.Dims...))
				item.MediaData = nil
				b := &batch.Batch{InputIDs: mlx.FromValues(tokens[i*8:(i+1)*8], 1, 8), SeqOffsets: []int32{int32(i * 8)}, SeqQueryLens: []int32{8}, Media: []batch.MediaItem{{Pos: item.Range[0], Features: features, Opaque: item.Opaque}}}
				hidden, _ := m.Forward(b, cache.Layers(caches))
				if err := g.CapturePrefill(b, hidden); err != nil {
					t.Fatal(err)
				}
			})
		}
		if g.prefilled != 16 {
			t.Fatalf("prefill boundary=%d", g.prefilled)
		}
		b := &batch.Batch{InputIDs: mlx.FromValues([]int32{2}, 1, 1), SeqOffsets: []int32{16}, SeqQueryLens: []int32{1}}
		hidden, _ := g.Forward(b, cache.Layers(caches))
		if _, err := g.Logits(2, hidden); err != nil {
			t.Fatal(err)
		}
		if len(g.points) != 0 || len(g.masks) != 0 || g.noPoint != nil {
			t.Fatal("prompt seed became a generated selection")
		}
		if !slices.Equal(g.positions, []int32{0, 0, 1, 1}) || !slices.Equal(g.pooling, []int32{0, 1, 2, 3, 7, 4, 6, -1, 8, 9, 10, 11, 15, 12, 14, -1}) {
			t.Fatalf("positions=%v pooling=%v", g.positions, g.pooling)
		}
		groundingCheckFloats(t, "multi image features", g.working.image.Floats(), []float32{-0.00968267862, -0.00415388541, 0.00946018938, -0.00256067468, 0.0117320418, -0.00189405133, 0.00653494056, 0.011964743, 0.0111031234, -0.0109877419, 0.0212836042, -0.0322187133, 0.00369966775, 0.0242047049, 0.0276398789, 0.0248828363, -0.00963002071, -0.0108472407, -0.00183256133, 0.00325146131, 0.012313135, 0.00930921733, 0.0135174431, -0.000170604093, -0.0032997271, -0.0114838667, 0.00210855855, -0.00343394792, 0.0104090925, 0.00654877163, 0.0130612757, 0.00648688059}, 2e-5)
		groundingCheckFloats(t, "multi patch keys", g.working.patchK.Floats(), []float32{1.9831363, 2.05981469, 2.08770514, 2.16438365, 1.85438371, 1.86583865, 2.20564413, 2.21709919, -0.819468856, 2.08170152, 2.92869687, 2.35181975, -0.912521482, 1.81476378, 2.72729659, 2.27256894}, 2e-5)
		func() {
			defer func() {
				if recover() == nil {
					t.Error("completed image was encoded twice")
				}
			}()
			g.EncodeMedia(second, mlx.Zeros(mlx.DTypeFloat32, second.Dims...))
		}()
		g.patch = 3
		h := mlx.FromValues([]float32{-.1875, -.125, -.0625, 0, .0625, .125, .1875, .25}, 1, 1, 8)
		groundingCheckFloats(t, "multi image mask", g.maskScores(h).Floats(), []float32{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0.35782817, 0.349104136, 0.344872326, 0.37667492, 0.374881059, 0.364892155, 0.360992879, 0.379398257, 0.370026141, 0.349091202, 0.375532448, 0.365205824, 0.383491695, 0.369017929, 0.367565632, 0.377300352, 0.361039042, 0.352103323, 0.36175409, 0.33961767, 0.386960566, 0.374269098, 0.362929016, 0.391807735, 0.363248169, 0.352705479, 0.384274781, 0.303107888, 0.384546071, 0.367616206, 0.370989919, 0.370334893, 0.366782248, 0.346798241, 0.373361051, 0.394533783, 0.381960124, 0.3722094, 0.359190077, 0.378235936, 0.359759152, 0.356104046, 0.380922705, 0.354449868, 0.38515237, 0.381070793, 0.353363335, 0.379244745, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0.430864602, 0.43324846, 0.442400724, 0.444405645, 0.451474518, 0.442728043, 0.436906308, 0.453132004, 0.448896021, 0.425638944, 0.454446048, 0.444472283, 0.466127306, 0.451598287, 0.4442375, 0.459338248, 0.439490676, 0.43055588, 0.446635038, 0.439191461, 0.466324151, 0.453983724, 0.441632509, 0.466698885, 0.440941453, 0.434611499, 0.458445996, 0.421320945, 0.466424316, 0.445638388, 0.446203023, 0.442520976, 0.450801849, 0.423847646, 0.454759985, 0.457167566, 0.465119094, 0.457946748, 0.442242831, 0.459326148, 0.432928145, 0.436666727, 0.459556788, 0.430895507, 0.473178148, 0.460021913, 0.432625026, 0.461766332, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}, 2e-5)
	})
}

func TestGroundingConfigRejectedAtLoad(t *testing.T) {
	for _, tc := range []struct {
		name, field string
		value       any
	}{
		{"query width", "point_query_dims", []int{3, 2, 1}},
		{"query count", "point_query_dims", []int{4, 2}},
		{"locations", "subpatch_location_size", 2},
		{"negative diffusion", "mask_diffusion_steps", -1},
		{"pointer theta", "pointer_rope_theta", 0},
		{"duplicate token", "point_patch_id", 25},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var cfg map[string]any
			if err := json.Unmarshal([]byte(groundingFixtureConfig), &cfg); err != nil {
				t.Fatal(err)
			}
			cfg[tc.field] = tc.value
			data, err := json.Marshal(cfg)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := newModel(testModelRoot(t, string(data))); err == nil {
				t.Fatal("invalid grounding configuration accepted at model load")
			}
		})
	}
}

func TestGroundingRejectsMalformedImageState(t *testing.T) {
	loaded, err := newModel(testModelRoot(t, groundingFixtureConfig))
	if err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := loaded.(*Model)
		if err := m.LoadWeights(groundingFixtureWeights()); err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{"position shape", "empty pooling row", "pixel shape"} {
			item := groundingFixtureItem()
			media := item.Opaque.(imageForwardState)
			switch name {
			case "position shape":
				media.patchPosShape = [3]int{2, 3, 4}
			case "empty pooling row":
				copy(media.tokenPooling[4:], []int32{-1, -1, -1, -1})
			case "pixel shape":
				item.Dims[2]--
			}
			item.Opaque = media
			g, err := m.NewGrounding([]int32{1, 16, 13, 17, 15, 12, 14, 17, 2}, []*model.PreparedItem{item})
			if err == nil || g != nil {
				if g != nil {
					g.Close()
				}
				t.Errorf("%s: expected nil state and an error, got %T, %v", name, g, err)
			}
		}
	})
}

func TestGroundingFirstListAndNoPointReference(t *testing.T) {
	loaded, err := newModel(testModelRoot(t, groundingFixtureConfig))
	if err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := loaded.(*Model)
		if err := m.LoadWeights(groundingFixtureWeights()); err != nil {
			t.Fatal(err)
		}
		m.GroundingHead.PatchQ.Weight = mlx.Zeros(mlx.DTypeFloat32, 4, 8)
		m.GroundingHead.PatchQ.Bias = mlx.FromValues([]float32{1, 1, 1, 1}, 4)
		g, err := m.newGrounding([]int32{1, 16, 13, 17, 15, 12, 14, 17, 2}, []*model.PreparedItem{groundingFixtureItem()})
		if err != nil {
			t.Fatal(err)
		}
		defer g.Close()
		g.prefilled = len(g.tokens)
		g.working = &groundingTensors{patchK: mlx.FromValues([]float32{-.2, -.2, -.2, -.2, -.2, -.2, -.2, -.2}, 2, 4), valid: mlx.FromValues([]float32{1, 1, 1, 1, 1, 1, 1, 1}, 2, 4)}
		hidden := mlx.Zeros(mlx.DTypeFloat32, 1, 1, 8)
		for i := range 2 {
			logits, err := g.Logits(20, hidden)
			if err != nil {
				t.Fatal(err)
			}
			if g.patch != 0 || g.rotateBy != 0 || g.patchResolved != (i == 0) || g.listStarted != (i == 0) {
				t.Fatalf("list step %d: patch=%d resolved=%v list=%v rotate=%d", i, g.patch, g.patchResolved, g.listStarted, g.rotateBy)
			}
			if g.noPoint == nil || math.Abs(*g.noPoint-.42723357677459717) > 1e-7 {
				t.Fatalf("no-point probability=%v", g.noPoint)
			}
			if i == 1 {
				for _, id := range []int{20, 21, 22, 23} {
					if logits.Floats()[id] != -1000000 {
						t.Fatalf("end-of-list token %d not constrained", id)
					}
				}
			}
		}
		content, err := g.Document([]int32{0}, false)
		if err != nil {
			t.Fatal(err)
		}
		var doc modelmolmo3.Document
		if err := json.Unmarshal([]byte(content), &doc); err != nil {
			t.Fatal(err)
		}
		if doc.Text != "a" || doc.MultiModal == nil || len(doc.MultiModal) != 0 {
			t.Fatalf("no-point document=%s", content)
		}
	})
}

func TestGroundingRequestIsolationAndCleanup(t *testing.T) {
	loaded, err := newModel(testModelRoot(t, groundingFixtureConfig))
	if err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := loaded.(*Model)
		if err := m.LoadWeights(groundingFixtureWeights()); err != nil {
			t.Fatal(err)
		}
		mlx.Eval(mlx.Collect(m)...)
		baseline := -1
		for range 4 {
			mlx.Scoped(func() {
				item := groundingFixtureItem()
				tokens := []int32{1, 16, 13, 17, 15, 12, 14, 17, 2}
				g, err := m.newGrounding(tokens, []*model.PreparedItem{item})
				if err != nil {
					t.Fatal(err)
				}
				defer g.Close()
				features := g.EncodeMedia(item, mlx.FromValues(item.MediaData, item.Dims...))
				item.MediaData = nil
				caches := m.NewCaches()
				defer groundingCloseCaches(caches)
				b := &batch.Batch{InputIDs: mlx.FromValues(tokens, 1, 9), SeqOffsets: []int32{0}, SeqQueryLens: []int32{9}, Media: []batch.MediaItem{{Pos: 1, Features: features, Opaque: item.Opaque}}}
				hidden, _ := g.Forward(b, cache.Layers(caches))
				h := hidden.Slice(mlx.Slice(), mlx.Slice(8, 9), mlx.Slice())
				for _, token := range []int32{21, 22, 23, 24, 25} {
					if _, err := g.Logits(token, h); err == nil {
						t.Fatalf("orphan/unsupported token %d accepted", token)
					}
				}
				for i, token := range []int32{20, 23} {
					b = &batch.Batch{InputIDs: mlx.FromValues([]int32{token}, 1, 1), SeqOffsets: []int32{int32(9 + i)}, SeqQueryLens: []int32{1}}
					hidden, _ = g.Forward(b, cache.Layers(caches))
					logits, err := g.Logits(token, hidden)
					if err != nil {
						t.Fatal(err)
					}
					mlx.Eval(logits)
				}
				mlx.Eval(g.masks...)
				// An overlapping request shares weights, never selections or tensors.
				other, err := m.newGrounding(tokens, []*model.PreparedItem{groundingFixtureItem()})
				if err != nil {
					t.Fatal(err)
				}
				if other.working != nil || other.noPoint != nil || other.patchResolved || len(other.masks) != 0 {
					t.Fatal("selection state leaked to a second request")
				}
				other.Close()
				plain, err := m.newGrounding([]int32{1}, nil)
				if err != nil {
					t.Fatal(err)
				}
				plainLogits, err := plain.Logits(1, h)
				if err != nil {
					t.Fatal(err)
				}
				got, want := plainLogits.Floats(), m.Unembed(h).Floats()
				for i := range got {
					if got[i] != want[i] {
						t.Fatalf("ordinary logit %d changed", i)
					}
				}
				for _, id := range []int{20, 21, 22, 23, 24, 25} {
					if !math.IsInf(float64(got[id]), -1) {
						t.Fatalf("ordinary token %d enabled", id)
					}
				}
				plain.Close()
				g.Close()
				g.Close()
				if _, err := g.Logits(1, h); err == nil {
					t.Fatal("closed grounding accepted logits")
				}
				if g.scope != nil || g.working != nil || len(g.masks) != 0 || len(g.images) != 0 {
					t.Fatal("request retained state after close")
				}
			})
			mlx.DefaultStream().Synchronize()
			current := mlx.ActiveMemory()
			if baseline >= 0 && current != baseline {
				t.Fatalf("request memory after close=%d, baseline=%d", current, baseline)
			}
			baseline = current
		}
	})
}

func TestGroundingCloseDuringPrefill(t *testing.T) {
	loaded, err := newModel(testModelRoot(t, groundingFixtureConfig))
	if err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := loaded.(*Model)
		if err := m.LoadWeights(groundingFixtureWeights()); err != nil {
			t.Fatal(err)
		}
		mlx.Eval(mlx.Collect(m)...)
		baseline := mlx.ActiveMemory()
		for range 3 {
			mlx.Scoped(func() {
				item := groundingFixtureItem()
				g, err := m.newGrounding([]int32{1, 16, 13, 17, 15, 12, 14, 17, 2}, []*model.PreparedItem{item})
				if err != nil {
					t.Fatal(err)
				}
				defer g.Close()
				mlx.Eval(g.EncodeMedia(item, mlx.FromValues(item.MediaData, item.Dims...)))
				b := &batch.Batch{SeqOffsets: []int32{1}, SeqQueryLens: []int32{1}}
				if err := g.CapturePrefill(b, mlx.Zeros(mlx.DTypeFloat32, 1, 1, 8)); err == nil {
					t.Fatal("prefill hole accepted")
				}
				// Cancellation and a prefill error use the same unconditional close.
			})
			mlx.DefaultStream().Synchronize()
			if current := mlx.ActiveMemory(); current != baseline {
				t.Fatalf("cancelled request retained %d bytes", current-baseline)
			}
		}
	})
}

func TestGroundingDocumentWithoutImages(t *testing.T) {
	loaded, err := newModel(testModelRoot(t, tinyConfig(t)))
	if err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		g, err := loaded.(*Model).NewGrounding([]int32{0}, nil)
		if err != nil {
			t.Fatalf("create document request: %v", err)
		}
		defer g.Close()
		content, err := g.Document([]int32{0}, false)
		if err != nil {
			t.Fatal(err)
		}
		var document struct {
			Text       string            `json:"text"`
			MultiModal []json.RawMessage `json:"multi_modal"`
			Type       string            `json:"type"`
		}
		if err := json.Unmarshal([]byte(content), &document); err != nil {
			t.Fatal(err)
		}
		if document.Text != "a" || document.Type != "text" || document.MultiModal == nil || len(document.MultiModal) != 0 {
			t.Fatalf("document = %s", content)
		}
		g.Close()
	})
}
