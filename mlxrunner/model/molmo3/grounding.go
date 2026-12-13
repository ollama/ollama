package molmo3

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
	modelmolmo3 "github.com/ollama/ollama/model/molmo3"
)

type groundingConfig struct {
	PointQueryDims             []int   `json:"point_query_dims"`
	SubpatchLocationSize       int     `json:"subpatch_location_size"`
	SubpatchHiddenSize         int     `json:"subpatch_hidden_size"`
	SubpatchConvKernel         int     `json:"subpatch_conv_kernel"`
	PatchPositionEmbeddingSize int     `json:"patch_position_embedding_size"`
	MaskDiffusionSteps         int     `json:"mask_diffusion_steps"`
	PointerRopeTheta           float32 `json:"pointer_rope_theta"`
}

func (c groundingConfig) validate(model *Config) error {
	if len(c.PointQueryDims) != 3 || c.PointQueryDims[0] <= 0 || c.PointQueryDims[0]%2 != 0 || c.PointQueryDims[1] <= 0 || c.PointQueryDims[2] <= 0 {
		return fmt.Errorf("molmo3: invalid point_query_dims %v", c.PointQueryDims)
	}
	if c.SubpatchLocationSize != 4 || c.SubpatchHiddenSize <= 0 || c.SubpatchConvKernel != 3 || c.PointerRopeTheta <= 0 || c.MaskDiffusionSteps < 0 || c.PatchPositionEmbeddingSize != 512 {
		return fmt.Errorf("molmo3: unsupported grounding configuration")
	}
	seen := map[int32]bool{}
	for _, id := range []int32{model.PointPatchID, model.PointSubpatchID, model.PointLocID, model.SegMaskID, model.CenterPatchID, model.CorrespondingPatchID} {
		if id <= 0 || id >= model.TextConfig.VocabSize || seen[id] {
			return fmt.Errorf("molmo3: invalid grounding token ID %d", id)
		}
		seen[id] = true
	}
	return nil
}

// GroundingHead contains immutable model weights, never request state.
type GroundingHead struct {
	Config                                       groundingConfig
	XNorm                                        *nn.RMSNorm
	PatchK, PatchQ, SubpatchQ, LocQ, MaskQ       *nn.Linear
	SubpatchHidden, MergeIn1, MergeIn2, MergeOut *nn.Linear
	SubpatchEmbedding                            *nn.Linear
	LocationEmbedding                            *nn.Embedding
}

func (h *GroundingHead) load(tensors map[string]*mlx.Array, eps float32) error {
	weight, err := requireTensor(tensors, "model.x_norm.weight")
	if err != nil {
		return err
	}
	h.XNorm = nn.NewRMSNorm(weight, eps)
	for _, projection := range []struct {
		target **nn.Linear
		name   string
		bias   bool
	}{
		{&h.PatchK, "patch_k", true},
		{&h.PatchQ, "patch_q", true},
		{&h.SubpatchQ, "subpatch_q", true},
		{&h.LocQ, "loc_q", true},
		{&h.MaskQ, "mask_q", true},
		{&h.SubpatchHidden, "subpatch_hidden", true},
		{&h.MergeIn1, "subpatch_loc_k.w_in1", false},
		{&h.MergeIn2, "subpatch_loc_k.w_in2", false},
		{&h.MergeOut, "subpatch_loc_k.w_out", true},
		{&h.SubpatchEmbedding, "build_subpatch_embeddings", true},
	} {
		*projection.target, err = visionLinear(tensors, "model."+projection.name, projection.bias)
		if err != nil {
			return err
		}
	}
	weight, err = requireTensor(tensors, "model.build_location_embeddings.weight")
	if err != nil {
		return err
	}
	h.LocationEmbedding = nn.NewEmbedding(weight)
	return nil
}

type groundingTensors struct {
	patchK, valid, subpatchK, vit, image, locK, diffusion *mlx.Array
}

func (w *groundingTensors) arrays() []*mlx.Array {
	return []*mlx.Array{w.patchK, w.valid, w.subpatchK, w.vit, w.image, w.locK, w.diffusion}
}

type groundingImage struct {
	encoded bool
	item    *model.PreparedItem
	media   imageForwardState
	// Positions in the prompt and in the high-resolution pointer sequence.
	tokenPositions, positions      []int32
	high                           []float32
	features, vit, conv, diffusion *mlx.Array
	working                        *groundingTensors
}

// Grounding owns the working tensors and selections of one document request.
// All methods run on the MLX worker. Tokens/items are borrowed, not copied.
type Grounding struct {
	model                          *Model
	tokens                         []int32
	images                         []groundingImage
	scope                          *mlx.Scope
	working                        *groundingTensors
	positions                      []int32
	pooling                        []int32
	prefilled                      int
	patch, subpatch, loc, rotateBy int
	patchResolved, listStarted     bool
	previous                       int32
	hasPrevious                    bool
	noPoint                        *float64
	points                         []modelmolmo3.GroundingPoint
	masks                          []*mlx.Array
	maskAnchors                    []int
	err                            error
}

var (
	_ model.GroundingModel = (*Model)(nil)
	_ model.GroundingState = (*Grounding)(nil)
)

func (m *Model) NewGrounding(tokens []int32, items []*model.PreparedItem) (model.GroundingState, error) {
	g, err := m.newGrounding(tokens, items)
	if err != nil {
		return nil, err
	}
	return g, nil
}

func (m *Model) newGrounding(tokens []int32, items []*model.PreparedItem) (*Grounding, error) {
	if m == nil || m.Config == nil || len(tokens) == 0 {
		return nil, fmt.Errorf("molmo3: grounding requires a model and prompt")
	}
	g := &Grounding{model: m, tokens: tokens}
	if len(items) > 0 {
		h := m.GroundingHead
		if m.Vision == nil || h == nil || h.XNorm == nil {
			return nil, fmt.Errorf("molmo3: missing grounding weights")
		}
	}
	end, highOffset := 0, int32(0)
	var rasterOffset int64
	for _, item := range items {
		if item == nil || item.Range[0] < end || item.Range[1] <= item.Range[0] || item.Range[1] > len(tokens) {
			return nil, fmt.Errorf("molmo3: invalid grounding image range")
		}
		media, ok := mediaImageState(item.Opaque)
		if !ok || len(item.Dims) != 3 || item.Dims[0] <= 0 || item.Dims[1] <= 0 || item.Dims[2] <= 0 || media.tokenPoolingShape[0] <= 0 || media.tokenPoolingShape[1] != 4 || len(media.tokenPooling)/4 != media.tokenPoolingShape[0] || len(media.tokenPooling)%4 != 0 {
			return nil, fmt.Errorf("molmo3: invalid grounding image geometry")
		}
		if item.Dims[1] != int(m.Config.VisionConfig.NumPositionEmbeddings) || item.Dims[2] != m.Vision.PatchEmbedding.Weight.Dim(1) || item.Dims[0] > math.MaxInt32/item.Dims[1] || media.patchPosShape != [3]int{item.Dims[0], item.Dims[1], 3} {
			return nil, fmt.Errorf("molmo3: image dimensions do not match grounding encoder")
		}
		raster := int64(item.Dims[0]) * int64(item.Dims[1])
		if raster > math.MaxInt32 || len(media.patchPosIDs) != int(raster)*3 {
			return nil, fmt.Errorf("molmo3: invalid grounding raster geometry")
		}
		if raster+rasterOffset > math.MaxInt32 {
			return nil, fmt.Errorf("molmo3: combined image raster is too large")
		}
		for _, ix := range media.tokenPooling {
			if ix < -1 || int64(ix) >= raster {
				return nil, fmt.Errorf("molmo3: invalid grounding pooling index %d", ix)
			}
			if ix >= 0 {
				g.pooling = append(g.pooling, ix+int32(rasterOffset))
			} else {
				g.pooling = append(g.pooling, -1)
			}
		}
		for row := range media.tokenPoolingShape[0] {
			valid := false
			for _, ix := range media.tokenPooling[row*4 : (row+1)*4] {
				valid = valid || ix >= 0
			}
			if !valid {
				return nil, fmt.Errorf("molmo3: empty grounding pooling row %d", row)
			}
		}
		rasterOffset += raster
		im := groundingImage{item: item, media: media}
		var high int32
		for pos := item.Range[0]; pos < item.Range[1]; pos++ {
			token := tokens[pos]
			if token != m.Config.ImagePatchID && token != m.Config.ImageLowResID {
				continue
			}
			im.tokenPositions = append(im.tokenPositions, int32(pos))
			im.positions = append(im.positions, highOffset+max(high-1, 0))
			if token == m.Config.ImagePatchID {
				im.positions[len(im.positions)-1] = highOffset + high
				high++
				im.high = append(im.high, 1)
			} else {
				im.high = append(im.high, 0)
			}
		}
		if len(im.tokenPositions) != media.tokenPoolingShape[0] || high == 0 {
			return nil, fmt.Errorf("molmo3: image tokens do not match grounding pooling")
		}
		highOffset += high
		g.positions = append(g.positions, im.positions...)
		g.images = append(g.images, im)
		end = item.Range[1]
	}
	g.scope = mlx.NewScope()
	return g, nil
}

// EncodeMedia runs the existing image encoder once. The caller borrows the
// returned connector features; only this request may attach/discard them.
func (g *Grounding) EncodeMedia(item *model.PreparedItem, data *mlx.Array) *mlx.Array {
	for i := range g.images {
		im := &g.images[i]
		if im.item != item {
			continue
		}
		if im.encoded {
			panic("molmo3: image encoded twice")
		}
		im.encoded = true
		m := im.media
		pool := mlx.FromValues(m.tokenPooling, 1, m.tokenPoolingShape[0], m.tokenPoolingShape[1])
		pos := mlx.FromValues(m.patchPosIDs, 1, m.patchPosShape[0], m.patchPosShape[1], m.patchPosShape[2])
		im.features, im.vit, im.conv, im.diffusion = g.model.Vision.encodeGrounding(data.ExpandDims(0), pool, pos)
		g.scope.Attach(im.features, im.vit, im.conv, im.diffusion)
		return im.features
	}
	panic("molmo3: unknown grounding image")
}

// CapturePrefill consumes raw hidden while it is live. Only image rows are
// projected; neither full prompt hidden nor pixels survive in the request.
// Completed ranges are idempotent so callers may also use Grounding.Forward.
func (g *Grounding) CapturePrefill(b *batch.Batch, hidden *mlx.Array) error {
	if g.scope == nil {
		return fmt.Errorf("molmo3: closed grounding request")
	}
	if g.err != nil {
		return g.err
	}
	if len(b.SeqOffsets) != 1 || len(b.SeqQueryLens) != 1 || hidden.NumDims() != 3 || hidden.Dim(0) != 1 || int(b.SeqQueryLens[0]) > hidden.Dim(1) {
		return fmt.Errorf("molmo3: grounding expects one request row, hidden %v", hidden.Dims())
	}
	offset, n := int(b.SeqOffsets[0]), int(b.SeqQueryLens[0])
	if offset >= len(g.tokens) {
		return nil
	}
	end := min(offset+n, len(g.tokens))
	if end <= g.prefilled {
		return nil
	}
	if offset != g.prefilled || n <= 0 {
		return fmt.Errorf("molmo3: incomplete grounding prefill at %d, want %d", offset, g.prefilled)
	}
	for i := range g.images {
		im := &g.images[i]
		if im.item.Range[1] <= offset || im.item.Range[0] >= end {
			continue
		}
		if im.item.Range[0] < offset || im.item.Range[1] > end {
			return fmt.Errorf("molmo3: grounding image split across prefill chunks")
		}
		if im.vit == nil {
			return fmt.Errorf("molmo3: image was not encoded before prefill")
		}
		mlx.Scoped(func() {
			indices := make([]int32, len(im.tokenPositions))
			for j, pos := range im.tokenPositions {
				indices[j] = pos - int32(offset)
			}
			x := hidden.Reshape(hidden.Dim(1), hidden.Dim(2)).TakeAxis(mlx.FromValues(indices, len(indices)), 0)
			im.working = g.buildImage(im, x)
			g.scope.Attach(im.working.patchK, im.working.valid, im.working.subpatchK, im.working.vit, im.working.locK)
			g.scope.Discard(im.vit, im.conv)
			im.vit, im.conv = nil, nil
		})
		mlx.Eval(im.working.arrays()...)
	}
	g.prefilled = end
	if g.working == nil && len(g.images) > 0 {
		ready := true
		for i := range g.images {
			ready = ready && g.images[i].working != nil
		}
		if ready {
			g.combineImages()
		}
	}
	return nil
}

func (g *Grounding) buildImage(im *groundingImage, raw *mlx.Array) *groundingTensors {
	h := g.model.GroundingHead
	c := h.Config
	p, s := im.media.tokenPoolingShape[0], im.media.tokenPoolingShape[1]
	x := h.XNorm.Forward(raw, g.model.Config.TextConfig.RMSNormEps)
	keys := groundingRoPE(h.PatchK.Forward(x), im.positions, c.PointerRopeTheta)
	valid := make([]float32, p*s)
	for i, v := range im.media.tokenPooling {
		if v >= 0 {
			valid[i] = im.high[i/s]
		}
	}
	vit := h.SubpatchHidden.Forward(im.vit.Reshape(p*s, im.vit.Dim(-1))).Reshape(p, s, c.SubpatchHiddenSize)
	merged := h.MergeIn1.Forward(vit.Add(im.conv).Reshape(p*s, c.SubpatchHiddenSize))
	context := mlx.BroadcastTo(x.ExpandDims(1), int32(p), int32(s), int32(x.Dim(1))).Reshape(p*s, x.Dim(1))
	merged = merged.Add(h.MergeIn2.Forward(context))
	half := merged.Dim(1) / 2
	value := merged.Slice(mlx.Slice(), mlx.Slice(0, half))
	gate := merged.Slice(mlx.Slice(), mlx.Slice(half, merged.Dim(1)))
	merged = h.MergeOut.Forward(value.Multiply(mlx.SiLU(gate)))
	sub := merged.Slice(mlx.Slice(), mlx.Slice(0, c.PointQueryDims[1])).Reshape(p, s, c.PointQueryDims[1])
	loc := merged.Slice(mlx.Slice(), mlx.Slice(c.PointQueryDims[1], merged.Dim(1))).Reshape(p, s, c.SubpatchLocationSize*c.SubpatchLocationSize, c.PointQueryDims[2])
	return &groundingTensors{patchK: keys, valid: mlx.FromValues(valid, p, s), subpatchK: sub, vit: vit, image: im.features, locK: loc, diffusion: im.diffusion}
}

func (g *Grounding) combineImages() {
	if len(g.images) == 1 {
		g.working = g.images[0].working
		return
	}
	var arrays []*mlx.Array
	mlx.Scoped(func() {
		for column := range g.images[0].working.arrays() {
			parts := make([]*mlx.Array, len(g.images))
			for i := range g.images {
				parts[i] = g.images[i].working.arrays()[column]
			}
			joined := mlx.Concatenate(parts, 0)
			g.scope.Attach(joined)
			g.scope.Discard(parts...)
			arrays = append(arrays, joined)
		}
	})
	g.working = &groundingTensors{patchK: arrays[0], valid: arrays[1], subpatchK: arrays[2], vit: arrays[3], image: arrays[4], locK: arrays[5], diffusion: arrays[6]}
	for i := range g.images {
		g.images[i].working = nil
		g.images[i].features = nil
	}
	mlx.Eval(arrays...)
}

// Forward adds the previous selection to the token following it, before the
// shared decoder layers. It also captures the final prompt-token handoff.
func (g *Grounding) Forward(b *batch.Batch, caches []cache.Layer) (*mlx.Array, *mlx.Array) {
	hidden := g.model.embedInput(b)
	if len(b.SeqOffsets) != 1 || len(b.SeqQueryLens) != 1 {
		g.err = fmt.Errorf("molmo3: grounding forward requires one request row")
	} else if int(b.SeqOffsets[0]) >= len(g.tokens) && g.working != nil && g.hasPrevious {
		var feedback *mlx.Array
		h := g.model.GroundingHead
		c := g.model.Config
		switch g.previous {
		case c.PointPatchID:
			if g.patchResolved {
				feedback = g.working.image.TakeAxis(mlx.FromValue(g.patch).AsType(mlx.DTypeInt32), 0)
			}
		case c.PointSubpatchID:
			features := g.working.vit.Slice(mlx.Slice(g.patch, g.patch+1), mlx.Slice(g.subpatch, g.subpatch+1), mlx.Slice())
			feedback = h.SubpatchEmbedding.Forward(features)
		case c.PointLocID:
			feedback = h.LocationEmbedding.Forward(mlx.FromValues([]int32{int32(g.loc)}, 1, 1))
		}
		if feedback != nil {
			hidden = hidden.Add(feedback.AsType(hidden.DType()).Reshape(1, 1, hidden.Dim(2)))
		}
	}
	hidden, aux := g.model.forward(b, caches, hidden)
	if g.err == nil {
		g.err = g.CapturePrefill(b, hidden)
	}
	return hidden, aux
}

// Logits resolves the token just forwarded, not its sampled successor. The
// ordinary Unembed suppression is deliberately untouched.
func (g *Grounding) Logits(token int32, hidden *mlx.Array) (*mlx.Array, error) {
	if g.scope == nil {
		return nil, fmt.Errorf("molmo3: closed grounding request")
	}
	if g.err != nil {
		return nil, g.err
	}
	if hidden.NumDims() != 3 || hidden.Dim(0) != 1 || hidden.Dim(1) != 1 {
		return nil, fmt.Errorf("molmo3: grounding logits expect one hidden row, got %v", hidden.Dims())
	}
	if len(g.images) == 0 {
		return g.model.Unembed(hidden), nil
	}
	if g.prefilled != len(g.tokens) || g.working == nil {
		return nil, fmt.Errorf("molmo3: grounding prefill is incomplete")
	}
	m := g.model
	c := m.Config
	head := m.GroundingHead
	logits := m.LMHead.Forward(m.Norm.Forward(hidden, c.TextConfig.RMSNormEps))
	h := head.XNorm.Forward(hidden, c.TextConfig.RMSNormEps)
	switch token {
	case c.CenterPatchID, c.CorrespondingPatchID:
		return nil, fmt.Errorf("molmo3: unsupported grounding token %d", token)
	case c.PointPatchID:
		q := groundingRoPE(head.PatchQ.Forward(h).Reshape(1, -1), g.positions[g.rotateBy:g.rotateBy+1], head.Config.PointerRopeTheta).Reshape(-1)
		scores := g.working.patchK.AsType(mlx.DTypeFloat32).Matmul(q.AsType(mlx.DTypeFloat32)).Divide(mlx.FromValue(float32(math.Sqrt(float64(q.Dim(0))))))
		valid := g.working.valid.SumAxis(-1, false).Greater(mlx.FromValue(float32(0)))
		scores = mlx.Where(valid, scores, mlx.FromValue(float32(-1000000)))
		scores = mlx.Concatenate([]*mlx.Array{scores, mlx.Zeros(mlx.DTypeFloat32, 1)}, 0)
		eop := scores.Dim(0) - 1
		prob := float64(mlx.SoftmaxAxis(scores, -1, true).Floats()[eop])
		if g.noPoint == nil {
			g.noPoint = &prob
		}
		if !g.listStarted && prob < 0.5 {
			scores = groundingSetLogit(scores, int32(eop), -1000000)
		}
		g.patch = groundingArgmax(scores)
		g.patchResolved = g.patch != eop
		g.listStarted = g.patchResolved
		if !g.patchResolved {
			g.patch, g.rotateBy = 0, 0
		} else {
			g.rotateBy = g.patch
		}
		keep := make([]bool, int(c.TextConfig.VocabSize))
		for i := range keep {
			keep[i] = !g.patchResolved
		}
		for _, id := range []int32{c.PointPatchID, c.PointSubpatchID, c.PointLocID, c.SegMaskID, c.CenterPatchID, c.CorrespondingPatchID} {
			keep[id] = g.patchResolved
		}
		logits = mlx.Where(mlx.FromValues(keep, len(keep)), logits, mlx.FromValue(float32(-1000000)))
	case c.PointSubpatchID:
		if !g.patchResolved || !g.hasPrevious || g.previous != c.PointPatchID {
			return nil, fmt.Errorf("molmo3: orphan subpatch token")
		}
		keys := g.working.subpatchK.TakeAxis(mlx.FromValue(g.patch).AsType(mlx.DTypeInt32), 0)
		q := head.SubpatchQ.Forward(h).Reshape(-1)
		g.subpatch = groundingArgmax(keys.AsType(mlx.DTypeFloat32).Matmul(q.AsType(mlx.DTypeFloat32)).Divide(mlx.FromValue(float32(math.Sqrt(float64(q.Dim(0)))))))
		logits = groundingSetLogit(logits, c.PointLocID, 100000)
	case c.SegMaskID:
		if !g.patchResolved || !g.hasPrevious || g.previous != c.PointPatchID {
			return nil, fmt.Errorf("molmo3: orphan mask token")
		}
		scores := g.maskScores(h)
		// Retain the resolved scores, not the decoder graph that produced them.
		mlx.Eval(scores)
		g.scope.Attach(scores)
		g.masks = append(g.masks, scores)
		g.maskAnchors = append(g.maskAnchors, g.patch)
	case c.PointLocID:
		if !g.patchResolved || !g.hasPrevious || g.previous != c.PointSubpatchID {
			return nil, fmt.Errorf("molmo3: orphan location token")
		}
		g.loc = groundingArgmax(head.LocQ.Forward(h).Reshape(-1))
		g.points = append(g.points, modelmolmo3.GroundingPoint{Patch: g.patch, Subpatch: g.subpatch, Location: g.loc})
	default:
		for _, id := range []int32{c.PointSubpatchID, c.PointLocID, c.SegMaskID} {
			logits = groundingSetLogit(logits, id, -1000000)
		}
	}
	for _, id := range []int32{c.CenterPatchID, c.CorrespondingPatchID} {
		logits = groundingSetLogit(logits, id, float32(math.Inf(-1)))
	}
	g.previous, g.hasPrevious = token, true
	return logits, nil
}

func (g *Grounding) maskScores(h *mlx.Array) *mlx.Array {
	head := g.model.GroundingHead
	q, s, l := head.Config.PointQueryDims[0], head.Config.PointQueryDims[1], head.Config.PointQueryDims[2]
	// The reference casts BEFORE splitting and applying pointer RoPE. Casting
	// afterward rounds the rotated token query back to BF16 and changes scores.
	query := head.MaskQ.Forward(h).AsType(mlx.DTypeFloat32).Reshape(1, q+s+l)
	token := groundingRoPE(query.Slice(mlx.Slice(), mlx.Slice(0, q)), g.positions[g.patch:g.patch+1], head.Config.PointerRopeTheta).Reshape(q)
	vit := query.Slice(mlx.Slice(), mlx.Slice(q, q+s)).Reshape(s)
	loc := query.Slice(mlx.Slice(), mlx.Slice(q+s, q+s+l)).Reshape(l)
	w := g.working
	a := w.patchK.AsType(mlx.DTypeFloat32).Matmul(token).Divide(mlx.FromValue(float32(math.Sqrt(float64(q))))).Reshape(-1, 1, 1)
	b := w.subpatchK.AsType(mlx.DTypeFloat32).Matmul(vit).Divide(mlx.FromValue(float32(math.Sqrt(float64(s))))).ExpandDims(-1)
	c := w.locK.AsType(mlx.DTypeFloat32).Matmul(loc).Divide(mlx.FromValue(float32(math.Sqrt(float64(l)))))
	scores := g.diffuse(a.Add(b).Add(c))
	return mlx.Where(w.valid.ExpandDims(-1).Greater(mlx.FromValue(float32(0))), scores.Sigmoid(), mlx.FromValue(float32(-1)))
}

func (g *Grounding) diffuse(scores *mlx.Array) *mlx.Array {
	p, s, n := scores.Dim(0), scores.Dim(1), scores.Dim(2)
	r := g.model.GroundingHead.Config.SubpatchLocationSize
	grid := int(g.model.Config.VisionConfig.ImageSize[0] / g.model.Config.VisionConfig.PatchSize)
	weights := g.working.diffusion.AsType(mlx.DTypeFloat32)
	crops := weights.Dim(0)
	var validRows, rasterRows []int32
	last := make(map[int32]int32)
	for i, row := range g.pooling {
		if row >= 0 {
			validRows = append(validRows, int32(i))
			rasterRows = append(rasterRows, row)
			last[row] = int32(i)
		}
	}
	if len(validRows) == 0 {
		return scores
	}
	// CPU reference assignment keeps the last score for a repeated raster
	// index. Parallel scatter to duplicate destinations otherwise races.
	var sourceRows, scatterRows []int32
	for i, row := range rasterRows {
		if last[row] == validRows[i] {
			sourceRows = append(sourceRows, validRows[i])
			scatterRows = append(scatterRows, row)
		}
	}
	flat := scores.Reshape(p*s, n)
	indices := mlx.BroadcastTo(mlx.FromValues(scatterRows, len(scatterRows), 1), int32(len(scatterRows)), int32(n))
	raster := mlx.Zeros(mlx.DTypeFloat32, crops*grid*grid, n).PutAlongAxis(indices, flat.TakeAxis(mlx.FromValues(sourceRows, len(sourceRows)), 0), 0)
	mask := raster.Reshape(crops, grid, grid, r, r).Transpose(0, 1, 3, 2, 4).Reshape(crops, 1, grid*r, grid*r)
	bounded := weights.Tanh().Divide(mlx.FromValue(float32(8)))
	edges := [][2]int{{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, -1}, {1, 0}, {1, 1}}
	for range g.model.GroundingHead.Config.MaskDiffusionSteps {
		padded := mlx.Pad(mask, []int{2, 3}, []int{1, 1}, []int{1, 1}, mlx.FromValue(float32(0)), "edge")
		delta := mlx.Zeros(mlx.DTypeFloat32, mask.Dims()...)
		for i, edge := range edges {
			neighbor := padded.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(1+edge[0], 1+edge[0]+grid*r), mlx.Slice(1+edge[1], 1+edge[1]+grid*r))
			weight := bounded.Slice(mlx.Slice(), mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice())
			delta = delta.Add(weight.Multiply(neighbor.Subtract(mask)))
		}
		mask = mask.Add(delta)
	}
	out := mask.Reshape(crops, grid, r, grid, r).Transpose(0, 1, 3, 2, 4).Reshape(crops*grid*grid, n)
	// Gather in ViT raster order, but scatter back into score-row destinations.
	values := out.TakeAxis(mlx.FromValues(rasterRows, len(rasterRows)), 0)
	dest := mlx.BroadcastTo(mlx.FromValues(validRows, len(validRows), 1), int32(len(validRows)), int32(n))
	return flat.PutAlongAxis(dest, values, 0).Reshape(p, s, n)
}

func groundingRoPE(x *mlx.Array, positions []int32, theta float32) *mlx.Array {
	dim := x.Dim(-1)
	half := dim / 2
	powers := mlx.Arange(0, float64(dim), 2, mlx.DTypeFloat32).Divide(mlx.FromValue(float32(dim)))
	freq := mlx.FromValue(float32(1)).Divide(mlx.FromValue(theta).Power(powers))
	angles := mlx.FromValues(positions, len(positions)).AsType(mlx.DTypeFloat32).ExpandDims(1).Multiply(freq)
	angles = mlx.Concatenate([]*mlx.Array{angles, angles}, -1)
	x32 := x.AsType(mlx.DTypeFloat32)
	rotated := mlx.Concatenate([]*mlx.Array{x32.Slice(mlx.Slice(), mlx.Slice(half, dim)).Negative(), x32.Slice(mlx.Slice(), mlx.Slice(0, half))}, -1)
	return x32.Multiply(mlx.Cos(angles)).Add(rotated.Multiply(mlx.Sin(angles))).AsType(x.DType())
}

func groundingSetLogit(logits *mlx.Array, id int32, value float32) *mlx.Array {
	return logits.Reshape(-1).SliceUpdate(mlx.FromValues([]float32{value}, 1).AsType(logits.DType()), mlx.Slice(int(id), int(id)+1)).Reshape(logits.Dims()...)
}

func groundingArgmax(x *mlx.Array) int {
	return int(x.AsType(mlx.DTypeFloat32).Argmax(-1, false).AsType(mlx.DTypeInt32).Int())
}

func (g *Grounding) Document(ids []int32, truncated bool) (string, error) {
	if g == nil || g.scope == nil || g.model.tok == nil {
		return "", fmt.Errorf("molmo3: closed grounding request or missing tokenizer")
	}
	if g.err != nil {
		return "", g.err
	}
	images := make([]modelmolmo3.DocumentImage, len(g.images))
	for i, im := range g.images {
		m := im.media
		images[i] = modelmolmo3.DocumentImage{Width: m.originalWidth, Height: m.originalHeight, TokenPooling: m.tokenPooling, TokenPoolingShape: m.tokenPoolingShape, Mapping: m.mapping, MappingShape: m.mappingShape, NumGlobalTokens: m.numGlobalTokens}
	}
	grounding := &modelmolmo3.DocumentGrounding{Points: g.points, NoPoint: g.noPoint, MaskAnchors: g.maskAnchors}
	for _, mask := range g.masks {
		grounding.MaskScores = append(grounding.MaskScores, modelmolmo3.DocumentMaskScores{Values: mask.Floats(), Shape: [3]int{mask.Dim(0), mask.Dim(1), mask.Dim(2)}})
	}
	document, err := modelmolmo3.DecodeDocument(g.model.tok.Decode(ids), grounding, images, modelmolmo3.DocumentDecodeOptions{Truncated: truncated})
	if err != nil {
		return "", err
	}
	data, err := json.Marshal(document)
	return string(data), err
}

func (g *Grounding) Close() {
	if g != nil && g.scope != nil {
		g.scope.Close()
		g.scope = nil
		g.tokens = nil
		g.images = nil
		g.working = nil
		g.positions = nil
		g.points = nil
		g.masks = nil
		g.maskAnchors = nil
		g.pooling = nil
	}
}
