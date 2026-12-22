package nemochonk

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestMTPSupported(t *testing.T) {
	trunk := `"dsa": {"topk": 8, "n_heads": 2, "head_dim": 32}`
	for _, c := range []struct {
		mtp string
		ok  bool
	}{
		{`"n_layers": 1, "norm_strategy": "megatron", "is_moe": true, "shortcut_moe": true, ` + trunk, true},
		{`"n_layers": 1, "norm_strategy": "megatron", "is_moe": true, "shortcut_moe": null, ` + trunk, true},
		{`"n_layers": 2, "norm_strategy": "megatron", "is_moe": true, ` + trunk, false},
		{`"n_layers": 1, "norm_strategy": "megatron", "is_moe": false, ` + trunk, false},
		{`"n_layers": 1, "norm_strategy": "megatron", "is_moe": true, "dsa": {"topk": 16, "n_heads": 2, "head_dim": 32}`, false},
	} {
		var cfg Config
		if err := json.Unmarshal([]byte(`{`+trunk+`, "mtp": {`+c.mtp+`}}`), &cfg); err != nil {
			t.Fatal(err)
		}
		if err := cfg.mtpSupported(); (err == nil) != c.ok {
			t.Errorf("mtp {%s}: err %v, want supported %v", c.mtp, err, c.ok)
		}
	}
}

func TestParsePattern(t *testing.T) {
	blocks, err := parsePattern("M-M*EM*-")
	if err != nil {
		t.Fatal(err)
	}
	want := []BlockSpec{
		{Mixer: 'M', FFN: '-', MixerIdx: 0, FFNIdx: 1},
		{Mixer: 'M', MixerIdx: 2, FFNIdx: -1},
		{Mixer: '*', FFN: 'E', MixerIdx: 3, FFNIdx: 4},
		{Mixer: 'M', MixerIdx: 5, FFNIdx: -1},
		{Mixer: '*', FFN: '-', MixerIdx: 6, FFNIdx: 7},
	}
	if len(blocks) != len(want) {
		t.Fatalf("got %d blocks, want %d", len(blocks), len(want))
	}
	for i := range want {
		if blocks[i] != want[i] {
			t.Errorf("block %d = %+v, want %+v", i, blocks[i], want[i])
		}
	}
	for _, bad := range []string{"-M", "MEE", "M?", ""} {
		if _, err := parsePattern(bad); err == nil {
			t.Errorf("parsePattern(%q) succeeded", bad)
		}
	}
}

// TestReferenceLogits compares the forward with the PyTorch reference on tiny
// random checkpoints. OLLAMA_TEST_NEMOCHONK_TINY lists directories, separated
// like PATH, each with params.json, runner.safetensors (the importer's tensor
// layout), ref.json (token IDs and the reference's FP32 logits) and, when the
// checkpoint has an MTP head, hidden.safetensors.
func TestReferenceLogits(t *testing.T) {
	dirs := os.Getenv("OLLAMA_TEST_NEMOCHONK_TINY")
	if dirs == "" {
		t.Skip("set OLLAMA_TEST_NEMOCHONK_TINY")
	}
	for _, dir := range filepath.SplitList(dirs) {
		t.Run(filepath.Base(dir), func(t *testing.T) { referenceLogits(t, dir) })
	}
}

// referenceLogits checks every forward path against the reference. Each
// fixture's arrays are freed when it ends, so the run stays under Metal's
// buffer count.
func referenceLogits(t *testing.T, dir string) {
	mlxtest.Run(t, func(t *mlxtest.T) { mlx.Scoped(func() { referenceLogitsScoped(t, dir) }) })
}

func referenceLogitsScoped(t *mlxtest.T, dir string) {
	data, err := os.ReadFile(filepath.Join(dir, "params.json"))
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := parseConfig(data)
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		IDs       []int32     `json:"ids"`
		Logits    [][]float32 `json:"logits"`
		MTPLogits [][]float32 `json:"mtp_logits"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}

	tensors := make(map[string]*mlx.Array)
	for name, arr := range mlx.Load(filepath.Join(dir, "runner.safetensors")) {
		tensors[name] = arr
	}
	m := &Model{cfg: cfg, quant: quantization{tensors: map[string]*model.TensorQuantInfo{}}}
	for name := range tensors {
		if filepath.Ext(name) == ".weight_scale" {
			m.quant.tensors[name[:len(name)-len("_scale")]] = &model.TensorQuantInfo{QuantType: "mxfp4", GroupSize: 32}
		}
	}
	if err := m.LoadWeights(tensors); err != nil {
		t.Fatal(err)
	}

	forward := func(ids []int32, offset int, caches []cache.Cache) *mlx.Array {
		b := &batch.Batch{
			InputIDs:     mlx.NewArrayInt32(ids, []int32{1, int32(len(ids))}),
			SeqOffsets:   []int32{int32(offset)},
			SeqQueryLens: []int32{int32(len(ids))},
		}
		var layers []cache.Layer
		if caches != nil {
			var err error
			layers, err = cache.Batch([][]cache.Cache{caches})
			if err != nil {
				t.Fatal(err)
			}
		}
		hidden, _ := m.Forward(b, layers)
		return m.Unembed(hidden).AsType(mlx.DTypeFloat32)
	}
	// A long sequence meets near-ties in routing and index selection that
	// BF16 can flip between paths. A flip may exceed the tolerance at a few
	// positions but must not change a clear argmax, and the runner's own
	// full forward is the baseline every other path must reproduce.
	nearTies := len(ref.IDs) >= int(sortedExpertRows)
	checkRows := func(name string, got *mlx.Array, rows [][]float32, from int) {
		mlx.Eval(got)
		margin := float32(0.1)
		if nearTies {
			margin = 0.5
		}
		worst, problems, rowWorst, err := compareLogitRows(got.Floats(), rows, from, margin)
		if err != nil {
			t.Fatalf("%s %s: %v", filepath.Base(dir), name, err)
		}
		for _, p := range problems {
			t.Errorf("%s: %s", name, p)
		}
		t.Logf("%s: max |logit diff| %.4f", name, worst)
		if err := withinTolerance(rowWorst); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}

	want := ref.Logits
	if nearTies {
		full := forward(ref.IDs, 0, nil)
		mlx.Eval(full)
		values, vocab := full.Floats(), len(ref.Logits[0])
		if err := matchesReferenceWithNearTies(values, ref.Logits); err != nil {
			t.Errorf("%s full vs reference: %v", filepath.Base(dir), err)
		}
		want = make([][]float32, len(ref.IDs))
		for i := range want {
			want[i] = values[i*vocab : (i+1)*vocab]
		}
		rows := sortedExpertRows
		sortedExpertRows = math.MaxInt32
		checkRows("unsorted experts", forward(ref.IDs, 0, nil), want, 0)
		sortedExpertRows = rows
	}
	check := func(name string, got *mlx.Array, from int) { checkRows(name, got, want, from) }
	check("full", forward(ref.IDs, 0, nil), 0)

	// Ranking one query per index block must select the same keys.
	budget := indexScoreBytes
	indexScoreBytes = 1
	check("full, one query per index block", forward(ref.IDs, 0, nil), 0)
	indexScoreBytes = budget

	// A missing GDP convolution is a load error, not a panic.
	for name := range tensors {
		if strings.HasSuffix(name, ".attention.q_conv1d.weight") {
			broken := maps.Clone(tensors)
			delete(broken, name)
			if err := (&Model{cfg: cfg, quant: m.quant}).LoadWeights(broken); err == nil || !strings.Contains(err.Error(), "q_conv1d") {
				t.Errorf("load without %s: %v", name, err)
			}
			break
		}
	}

	switch {
	case cfg.MTP == nil:
		if m.MTP != nil {
			t.Error("MTP head loaded for a checkpoint without one")
		}
	case cfg.mtpSupported() != nil:
		if m.MTP != nil || m.SelfDraft() != nil {
			t.Error("unsupported MTP head loaded")
		}
	case m.MTP == nil:
		t.Fatal("MTP head not loaded")
	default:
		referenceMTP(t, m, dir, ref.IDs, ref.MTPLogits, checkRows)
	}

	// Prefill then decode, split around the indexer's top-k so the first
	// sparse selection lands in prefill or in decode.
	topK := cfg.dsaTopK()
	for _, split := range []int{topK - 1, topK, topK + 1, 8} {
		if split >= len(ref.IDs) {
			continue
		}
		caches := m.NewCaches()
		check(fmt.Sprintf("prefill %d", split), forward(ref.IDs[:split], 0, caches), 0)
		var steps []*mlx.Array
		for i := split; i < len(ref.IDs); i++ {
			steps = append(steps, forward(ref.IDs[i:i+1], i, caches))
		}
		check(fmt.Sprintf("decode after %d", split), mlx.Concatenate(steps, 1), split)
		freeCaches(caches)
	}

	// Prefill in chunks of seven, crossing the top-k boundary mid-chunk.
	caches := m.NewCaches()
	var chunks []*mlx.Array
	for i := 0; i < len(ref.IDs); i += 7 {
		chunks = append(chunks, forward(ref.IDs[i:min(i+7, len(ref.IDs))], i, caches))
	}
	check("chunked prefill", mlx.Concatenate(chunks, 1), 0)
	freeCaches(caches)

	// One prefill for two requests of different lengths in one padded
	// batch, both crossing the top-k.
	if n0, n1 := min(topK+3, len(ref.IDs)), min(topK+1, len(ref.IDs)); n1 < n0 {
		ids := make([]int32, 2*n0)
		copy(ids, ref.IDs[:n0])
		copy(ids[n0:], ref.IDs[:n1])
		hidden, _ := m.Forward(&batch.Batch{
			InputIDs:     mlx.NewArrayInt32(ids, []int32{2, int32(n0)}),
			SeqOffsets:   []int32{0, 0},
			SeqQueryLens: []int32{int32(n0), int32(n1)},
		}, nil)
		logits := m.Unembed(hidden).AsType(mlx.DTypeFloat32)
		for row, n := range []int{n0, n1} {
			check("padded batched prefill", mlx.SliceStartStop(logits, []int32{int32(row), 0, 0}, []int32{int32(row) + 1, int32(n), cfg.VocabSize}), 0)
		}
	}

	// One decode step for two requests at different positions in one batch.
	a, b := m.NewCaches(), m.NewCaches()
	defer freeCaches(a)
	defer freeCaches(b)
	at := []int{min(topK-1, len(ref.IDs)-3), len(ref.IDs) - 2}
	forward(ref.IDs[:at[0]], 0, a)
	forward(ref.IDs[:at[1]], 0, b)
	layers, err := cache.Batch([][]cache.Cache{a, b})
	if err != nil {
		t.Fatal(err)
	}
	hidden, _ := m.Forward(&batch.Batch{
		InputIDs:     mlx.NewArrayInt32([]int32{ref.IDs[at[0]], ref.IDs[at[1]]}, []int32{2, 1}),
		SeqOffsets:   []int32{int32(at[0]), int32(at[1])},
		SeqQueryLens: []int32{1, 1},
	}, layers)
	logits := m.Unembed(hidden).AsType(mlx.DTypeFloat32)
	for row, pos := range at {
		check("batched decode", mlx.SliceStartStop(logits, []int32{int32(row), 0, 0}, []int32{int32(row) + 1, 1, cfg.VocabSize}), pos)
	}
}

func freeCaches(caches []cache.Cache) {
	for _, c := range caches {
		c.Free()
	}
}

// referenceMTP checks the MTP head's first draft step over the shifted
// sequence: token i+1 with the target's hidden at i, from the reference.
func referenceMTP(t *mlxtest.T, m *Model, dir string, ids []int32, want [][]float32, checkRows func(string, *mlx.Array, [][]float32, int)) {
	var refHidden *mlx.Array
	for _, arr := range mlx.Load(filepath.Join(dir, "hidden.safetensors")) {
		refHidden = arr
	}
	// The head has near-ties of its own, so only the first 11 steps are checked.
	n := int32(min(len(ids)-1, 11))
	draftCaches := m.SelfDraft().NewCaches()
	defer freeCaches(draftCaches)
	layers, err := cache.Batch([][]cache.Cache{draftCaches})
	if err != nil {
		t.Fatal(err)
	}
	hidden, _ := m.SelfDraft().Forward(&batch.Batch{
		InputIDs:     mlx.NewArrayInt32(ids[1:n+1], []int32{1, n}),
		Hidden:       mlx.SliceStartStop(refHidden, []int32{0, 0, 0}, []int32{1, n, m.cfg.Dim}),
		SeqOffsets:   []int32{0},
		SeqQueryLens: []int32{n},
	}, nil, layers)
	checkRows("mtp", m.Unembed(hidden).AsType(mlx.DTypeFloat32), want, 0)
}

// compareLogitRows compares rows of logits from position from with the
// reference's and returns the worst difference overall and per row. Any
// non-finite value is an error, before it can reach the maximum or an argmax.
// A different argmax is reported only when the reference separates the two
// tokens by more than margin.
func compareLogitRows(values []float32, want [][]float32, from int, margin float32) (worst float64, problems []string, rowWorst []float64, err error) {
	vocab := len(want[0])
	for i, v := range values {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return 0, nil, nil, fmt.Errorf("position %d vocab %d is %v", from+i/vocab, i%vocab, v)
		}
	}
	for i := range len(values) / vocab {
		ref, row := want[from+i], values[i*vocab:(i+1)*vocab]
		argmax, refArgmax := 0, 0
		rw := 0.0
		for j := range vocab {
			rw = max(rw, math.Abs(float64(row[j]-ref[j])))
			if row[j] > row[argmax] {
				argmax = j
			}
			if ref[j] > ref[refArgmax] {
				refArgmax = j
			}
		}
		worst = max(worst, rw)
		rowWorst = append(rowWorst, rw)
		if gap := ref[refArgmax] - ref[argmax]; gap > margin {
			problems = append(problems, fmt.Sprintf("position %d argmax %d, reference %d by %.3f", from+i, argmax, refArgmax, gap))
		}
	}
	return worst, problems, rowWorst, nil
}

// withinTolerance checks each position's worst logit difference: 0.2 allows
// the BF16 error accumulated over the blocks, at logit std ~1. A near-tie may
// push a few positions of a sequence past that, but never past 0.5: even the
// short tiny checkpoints have one (the base one's second sparse layer
// separates its 6th and 7th index scores by 0.0045 at position 7, which then
// differs by 0.31). A single position gets no such allowance.
func withinTolerance(rowWorst []float64) error {
	over, allowed := 0, 0
	if len(rowWorst) > 1 {
		allowed = max(1, len(rowWorst)/20)
	}
	for i, w := range rowWorst {
		if w > 0.5 {
			return fmt.Errorf("position %d of %d differs by %.4f", i, len(rowWorst), w)
		}
		if w > 0.2 {
			over++
		}
	}
	if over > allowed {
		return fmt.Errorf("%d of %d positions differ by more than 0.2", over, len(rowWorst))
	}
	return nil
}

func TestWithinTolerance(t *testing.T) {
	want := [][]float32{{0, 1, 5}, {2, 0, 1}}
	shifted := []float32{100, 101, 105, 102, 100, 101}
	_, problems, rowWorst, err := compareLogitRows(shifted, want, 0, 0.1)
	if err != nil || len(problems) != 0 {
		t.Fatalf("shifted logits: problems %v err %v", problems, err)
	}
	if withinTolerance(rowWorst) == nil {
		t.Error("a uniform shift of 100 passed")
	}
	for _, tc := range []struct {
		rowWorst []float64
		ok       bool
	}{
		{[]float64{0.1}, true},
		{[]float64{0.3}, false},
		{[]float64{0.1, 0.3, 0.1}, true},
		{[]float64{0.1, 0.6, 0.1}, false},
		{[]float64{0.3, 0.3, 0.1}, false},
	} {
		if err := withinTolerance(tc.rowWorst); (err == nil) != tc.ok {
			t.Errorf("withinTolerance(%v) = %v", tc.rowWorst, err)
		}
	}
}

func TestCompareLogitsRejectsNonFinite(t *testing.T) {
	want := [][]float32{{0, 1, 5}, {2, 0, 1}}
	got := []float32{0, 1, 5, 2, 0, 1}
	if worst, problems, _, err := compareLogitRows(got, want, 0, 0.1); err != nil || worst != 0 || len(problems) != 0 {
		t.Fatalf("identical logits: worst %v problems %v err %v", worst, problems, err)
	}
	for _, bad := range []float32{float32(math.NaN()), float32(math.Inf(1))} {
		// A non-winning logit: the argmax stays at the reference's.
		got := []float32{0, 1, 5, 2, bad, 1}
		if _, _, _, err := compareLogitRows(got, want, 0, 0.1); err == nil || !strings.Contains(err.Error(), "position 1 vocab 1") {
			t.Errorf("%v in a non-winning logit: err %v", bad, err)
		}
	}
}

// matchesReferenceWithNearTies checks a long sequence's logits against the
// reference where BF16 near-ties in routing and index selection flip some
// positions and the flips then propagate. All logits must be finite, the
// first positions must match closely, every winner must be within 0.5 of the
// reference's winner by the reference's own logits, and at least 80% of
// winners must agree.
func matchesReferenceWithNearTies(values []float32, want [][]float32) error {
	const prefix = 8
	_, problems, rowWorst, err := compareLogitRows(values, want, 0, 0.5)
	if err != nil {
		return err
	}
	for i, w := range rowWorst[:min(prefix, len(rowWorst))] {
		if w > 0.2 {
			return fmt.Errorf("position %d differs by %.4f", i, w)
		}
	}
	if len(problems) > 0 {
		return errors.New(problems[0])
	}
	vocab, agree := len(want[0]), 0
	for i := range len(values) / vocab {
		if argmax(values[i*vocab:(i+1)*vocab]) == argmax(want[i]) {
			agree++
		}
	}
	if rows := len(values) / vocab; agree*5 < rows*4 {
		return fmt.Errorf("%d of %d winners agree", agree, rows)
	}
	return nil
}

func argmax(row []float32) int {
	best := 0
	for j := range row {
		if row[j] > row[best] {
			best = j
		}
	}
	return best
}

func TestMatchesReferenceWithNearTies(t *testing.T) {
	// The reference's top two are a near-tie; the third token is far behind.
	want := make([][]float32, 64)
	for i := range want {
		want[i] = []float32{1, 0.99, -100}
	}
	// pick returns logits that choose token tok at positions from..63.
	pick := func(from, tok int) []float32 {
		values := make([]float32, 0, 3*len(want))
		for i := range want {
			row := slices.Clone(want[i])
			if i >= from {
				row[tok] = 2
			}
			values = append(values, row...)
		}
		return values
	}
	for _, c := range []struct {
		name   string
		values []float32
		ok     bool
	}{
		{"identical", pick(64, 0), true},
		{"runner-up in a near-tie", pick(52, 1), true},
		{"distant third token", pick(52, 2), false},
		{"too few winners agree", pick(51, 1), false},
		{"early position differs", pick(7, 0), false},
		{"non-finite logit", func() []float32 { v := pick(64, 0); v[100] = float32(math.NaN()); return v }(), false},
	} {
		if err := matchesReferenceWithNearTies(c.values, want); (err == nil) != c.ok {
			t.Errorf("%s: err %v, want ok %v", c.name, err, c.ok)
		}
	}
}
