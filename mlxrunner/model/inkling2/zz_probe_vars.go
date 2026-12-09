package inkling2

import (
	"fmt"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"os"
	"strconv"
)

var probeGatherChunk, _ = strconv.Atoi(os.Getenv("INK_GATHER_CHUNK"))

var RelUltra = os.Getenv("INK_REL_ULTRA") != ""

// Stubs for the route probe (hook not applied in this tree).
var (
	ProbeRouteOn bool
	ProbeRoutes  []*mlx.Array
)
var probeNoMMA = os.Getenv("INK_NOMMA") != ""

var probeGraphDumped bool

func probeDumpGraph(b *batch.Batch, hidden *mlx.Array) {
	path := os.Getenv("INK_GRAPHDUMP")
	if path == "" || probeGraphDumped || b.InputIDs.Dim(0) != 4 {
		return
	}
	probeGraphDumped = true
	mlx.PrintGraphTo(path+"_"+strconv.Itoa(b.InputIDs.Dim(1)), hidden)
}

var probePlanBatch = func() int {
	if v, err := strconv.Atoi(os.Getenv("INK_PLAN_BATCH")); err == nil {
		return v
	}
	return 4
}()
var probeNoShortPlan = os.Getenv("INK_NOSHORTPLAN") != "" // PROBE

var probeDraftBits, probeDraftVBits = func() (int, int) { // PROBE
	b, err := strconv.Atoi(os.Getenv("INK_DRAFTBITS"))
	if err != nil {
		return -1, -1
	}
	v, _ := strconv.Atoi(os.Getenv("INK_DRAFTVBITS"))
	return b, v
}()

var probeSMCols, probeSMStaged = func() (int, int) {
	c, s := 0, 0
	fmt.Sscan(os.Getenv("INK_SM_COLS"), &c)
	fmt.Sscan(os.Getenv("INK_SM_STAGED"), &s)
	return c, s
}()

var probeVO, probeDispatch, probeDispatchDown = func() (int, int, int) {
	a, b, c := 0, 0, 0
	fmt.Sscan(os.Getenv("INK_VO"), &a)
	fmt.Sscan(os.Getenv("INK_DISPATCH"), &b)
	fmt.Sscan(os.Getenv("INK_DISPATCH_DOWN"), &c)
	return a, b, c
}()

var probeRun, _ = strconv.Atoi(os.Getenv("INK_RUN")) // PROBE

var probeSMSG, _ = strconv.Atoi(os.Getenv("INK_SM_SG")) // PROBE

var probeShapesSeen = map[string]int{}

// probeShape prints each kernel shape once when INK_SHAPES is set.
func probeShape(name string, dims ...int) { // PROBE
	if os.Getenv("INK_SHAPES") == "" {
		return
	}
	k := fmt.Sprint(name, dims)
	probeShapesSeen[k]++
	if probeShapesSeen[k] == 1 {
		fmt.Println("SHAPE", k)
	}
}

var probeCols16, _ = strconv.Atoi(os.Getenv("INK_COLS16")) // PROBE

var probeTMSplit, _ = strconv.Atoi(os.Getenv("INK_TM_SPLIT"))   // PROBE
var probeTMBlocks, _ = strconv.Atoi(os.Getenv("INK_TM_BLOCKS")) // PROBE
var probeNoTensorMatmul = os.Getenv("INK_NO_TM") != ""          // PROBE

var probeTMKTile, _ = strconv.Atoi(os.Getenv("INK_TM_KT")) // PROBE

var probeExpertMatrix = func() int { // PROBE
	if os.Getenv("INK_EXPERT_MATRIX") != "" {
		return 1
	}
	return 0
}()

var probeLCCols, _ = strconv.Atoi(os.Getenv("INK_LC_COLS"))   // PROBE
var probeLCTile, _ = strconv.Atoi(os.Getenv("INK_LC_TILE"))   // PROBE
var probeLCGroup, _ = strconv.Atoi(os.Getenv("INK_LC_GROUP")) // PROBE

var probeMMAMin = func() int { // PROBE
	if v, err := strconv.Atoi(os.Getenv("INK_MMA_MIN")); err == nil {
		return v
	}
	return 4096
}()

var probeRunSlots, _ = strconv.Atoi(os.Getenv("INK_RUN_SLOTS")) // PROBE

var probeMatrixAll = os.Getenv("INK_MATRIX_ALL") != "" // PROBE

var probeMatrixDispatch = func() int { // PROBE
	if v, err := strconv.Atoi(os.Getenv("INK_MATRIX_DISPATCH")); err == nil {
		return v
	}
	return 64
}()

func probeShortMin() int { // PROBE
	if probeMatrixAll {
		return 1
	}
	return 5
}

var probeNoTensorQ8 = os.Getenv("INK_NO_TQ8") != "" // PROBE

var probeTQ8Chunks, _ = strconv.Atoi(os.Getenv("INK_TQ8_CHUNKS")) // PROBE

// probeRowTile caps the rows one SIMD group of the grouped short products
// computes (INK_ROWTILE). PROBE
var probeRowTile = func() int { n, _ := strconv.Atoi(os.Getenv("INK_ROWTILE")); return n }()

// probeRowPad compiles the grouped short products for at least this many
// rows (INK_ROWPAD). PROBE
var probeRowPad = func() int { n, _ := strconv.Atoi(os.Getenv("INK_ROWPAD")); return n }()

// probeNoRoutePrep keeps the separate top-k, quantizer and route-table
// launches (INK_NO_ROUTEPREP). PROBE
var probeNoRoutePrep = os.Getenv("INK_ROUTEPREP") == ""

// ZZSetRoutePrep toggles the fused routing launch for bit-exactness probes. PROBE
func ZZSetRoutePrep(on bool) { probeNoRoutePrep = !on }

// probeRoutePrepNoQuant leaves the activation quantizer out of the fused
// routing launch (INK_RP_NOQUANT). PROBE
var probeRoutePrepNoQuant = os.Getenv("INK_RP_NOQUANT") != ""

// ZZMark, when set, is called after synchronous probe evaluations. PROBE
var ZZMark func(string)

// probeHeadPlan overrides the 4-bit head plan (INK_HEADPLAN). PROBE
var probeHeadPlan = os.Getenv("INK_HEADPLAN")

// probeW4A16 runs experts with BF16 activations (INK_W4A16). PROBE
var probeW4A16 = os.Getenv("INK_W4A16") != ""

// probeTapOffset shifts the draft's inner taps by INK_TAP_OFFSET visits. PROBE
var probeTapOffset = func() int {
	v, _ := strconv.Atoi(os.Getenv("INK_TAP_OFFSET"))
	return v
}()

// probeTapMode picks the draft tap tensor (INK_TAPMODE): "" partial, "sum"
// all blocks plus partial, "mix" the visit's attention-input mixture. PROBE
var probeTapMode = os.Getenv("INK_TAPMODE")

func probeTapFeature(state residualStream, l *decoderLayer, cfg textConfig) *mlx.Array {
	switch {
	case probeTapMode == "sum" && len(state.blocks) != 0:
		total := state.partial.AsType(mlx.DTypeFloat32)
		for _, b := range state.blocks {
			total = mlx.Add(total, b.AsType(mlx.DTypeFloat32))
		}
		return total.AsType(state.partial.DType())
	case probeTapMode == "mix" && len(state.blocks) != 0 && l.AttentionQuery != nil:
		mixed := state.mix(l.AttentionQuery, cfg.NormalizeResidualValues)
		if l.AttentionQuery.NumDims() != 1 {
			mixed = selectMessage(mixed, 0)
		}
		return mixed.AsType(state.partial.DType())
	}
	return state.partial
}

var ZZNoSubmit = os.Getenv("INK_NOSUBMIT") != ""
var ZZFakeAtt = os.Getenv("INK_FAKEATT") != ""
var probeNoEarly = os.Getenv("INK_NO_EARLY") != ""

var probeHeadCols, _ = strconv.Atoi(os.Getenv("INK_HEAD_COLS")) // PROBE
var probeHeadSG, _ = strconv.Atoi(os.Getenv("INK_HEAD_SG"))     // PROBE
var probeHeadUnstaged = os.Getenv("INK_HEAD_UNSTAGED") != ""    // PROBE
var probeHeadStaged = os.Getenv("INK_HEAD_STAGED") != ""        // PROBE
var probeNoConvDefer = os.Getenv("INK_NOCONVDEFER") != ""       // PROBE

var zzStubExperts = os.Getenv("INK_STUB_EXPERTS") != "" // PROBE

// ZZVisitHook sees each visit's residual partial. PROBE
var ZZVisitHook func(visit int, partial *mlx.Array)

// ZZStageHook sees named stages inside a layer. PROBE
var ZZStageHook func(stage string, x *mlx.Array)

var zzStubAtt = os.Getenv("INK_STUB_ATT") != "" // PROBE

// ZZMark2 marks draft build phases. PROBE
var ZZMark2 func(string)

// probeQ8Attention quantizes BF16 attention projections to 8-bit affine (INK_Q8_ATTN). PROBE
var probeQ8Attention = os.Getenv("INK_Q8_ATTN") != ""

var probeStubAttHistory = os.Getenv("INK_STUB_ATT_HIST") != "" // PROBE
