package qwen4_exp

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"os"
	"slices"
	"strings"
	"sync"

	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
)

var errHostPLEUnsupported = errors.New("host-backed PLE requires standard NVFP4")

type hostPLEShard struct {
	file *os.File

	weightStart   int64
	scaleStart    int64
	rows          int
	weightColumns int
	scaleColumns  int
	globalScale   float32 // MLX representation; zero means no scale was stored.
}

type hostPLETable struct {
	shards         []*hostPLEShard
	rows           int
	weightColumns  int
	scaleColumns   int
	rowBytes       int
	hasGlobalScale bool

	// cache holds recently read rows; misses are read on the pool (ple_rows.go).
	cache *pleRowCache

	// stages counts the row stages in flight; close waits for them, so a
	// stage's readers never touch a closed shard.
	stages sync.WaitGroup
}

func (m *Model) SkippedTensorNames() []string {
	return hostPLETensorNames(m.hostPLE)
}

func hostPLETensorNames(tables map[string]*hostPLETable) []string {
	var names []string
	for prefix, table := range tables {
		for i := range table.shards {
			name := fmt.Sprintf("%s.ple_embedding.ngram_embedding.shard_%d.weight", prefix, i)
			names = append(names, name, name+".scale", name+".global_scale")
		}
	}
	return names
}

// HostBackedTensorNames reports the PLE tensors the loader will read from host
// storage and the row caches the loader holds for them. Unsupported PLE
// quantization falls back to GPU-resident weights.
func HostBackedTensorNames(root *model.Root) ([]string, uint64, error) {
	data, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, 0, err
	}
	cfg, err := parseConfig(data)
	if err != nil {
		return nil, 0, err
	}
	tables, err := openHostPLETables(root, &cfg, 0)
	if err != nil {
		return nil, 0, err
	}
	defer closeHostPLETables(tables)
	var cacheBytes uint64
	for _, table := range tables {
		cacheBytes += uint64(pleRowCacheBytes(pleCacheRows, table.rowBytes))
	}
	return hostPLETensorNames(tables), cacheBytes, nil
}

// openHostPLETables opens the streamed PLE shards. cacheRows sizes each
// table's row cache; zero opens the shards for their metadata only.
func openHostPLETables(root *model.Root, cfg *Config, cacheRows int) (map[string]*hostPLETable, error) {
	headCount := (cfg.NGramSize - 1) * cfg.HeadsPerNGram
	if headCount <= 0 || cfg.PLEEmbedDim%headCount != 0 {
		return nil, nil
	}
	rowWidth := int(cfg.PLEEmbedDim / headCount)

	layers := make(map[string]manifest.Layer)
	for _, layer := range root.Manifest.TensorLayers() {
		layers[layer.Name] = layer
	}

	tables := make(map[string]*hostPLETable, len(cfg.PLELayerIDs))
	rowsPerShard := 0
	for _, id := range cfg.PLELayerIDs {
		prefix := fmt.Sprintf("model.language_model.layers.%d.ple", id-1)
		table, err := openHostPLETable(layers, root.AllTensorQuant(), prefix, int(cfg.SplitNGramParts), rowWidth, cacheRows)
		if errors.Is(err, errHostPLEUnsupported) {
			closeHostPLETables(tables)
			return nil, nil
		}
		if err != nil {
			closeHostPLETables(tables)
			return nil, fmt.Errorf("%s: %w", prefix, err)
		}
		tables[prefix] = table
		rowsPerShard = table.rows
	}
	if cacheRows == 0 {
		return tables, nil
	}
	slog.Info("enabled streamed Qwen PLE",
		"layers", len(tables),
		"shards_per_layer", cfg.SplitNGramParts,
		"rows_per_shard", rowsPerShard,
		"row_bytes", tablesRowBytes(rowWidth),
		"cache_rows", cacheRows,
		"cache_mib", pleRowCacheBytes(cacheRows, tablesRowBytes(rowWidth))>>20,
		"readers", pleReaders)
	return tables, nil
}

// tablesRowBytes is one packed row: weight nibbles then group scales.
func tablesRowBytes(rowWidth int) int {
	return rowWidth/8*4 + rowWidth/16
}

func openHostPLETable(layers map[string]manifest.Layer, quant map[string]*model.TensorQuantInfo, prefix string, shardCount, rowWidth, cacheRows int) (*hostPLETable, error) {
	table := &hostPLETable{
		shards:        make([]*hostPLEShard, shardCount),
		weightColumns: rowWidth / 8,
		scaleColumns:  rowWidth / 16,
	}
	table.rowBytes = table.weightColumns*4 + table.scaleColumns
	raiseOpenFileLimit()
	for i := range shardCount {
		name := fmt.Sprintf("%s.ple_embedding.ngram_embedding.shard_%d.weight", prefix, i)
		layer, ok := layers[name]
		if !ok {
			table.close()
			return nil, fmt.Errorf("missing tensor layer %q", name)
		}
		path, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			table.close()
			return nil, fmt.Errorf("resolve %s: %w", name, err)
		}
		shard, err := openHostPLEShard(path, name, rowWidth, quant[name])
		if err != nil {
			table.close()
			return nil, fmt.Errorf("open %s: %w", name, err)
		}
		switch {
		case i == 0:
			table.rows = shard.rows
		case shard.rows != table.rows:
			shard.close()
			table.close()
			return nil, fmt.Errorf("shard %d has %d rows, want %d", i, shard.rows, table.rows)
		case shard.weightColumns != table.weightColumns || shard.scaleColumns != table.scaleColumns:
			shard.close()
			table.close()
			return nil, fmt.Errorf("shard %d has shape [%d,%d], want columns [%d,%d]", i, shard.weightColumns, shard.scaleColumns, table.weightColumns, table.scaleColumns)
		}
		table.shards[i] = shard
		table.hasGlobalScale = table.hasGlobalScale || shard.globalScale != 0
	}
	if cacheRows > 0 {
		table.cache = newPleRowCache(cacheRows, table.rowBytes)
	}
	return table, nil
}

func openHostPLEShard(path, name string, rowWidth int, quant *model.TensorQuantInfo) (*hostPLEShard, error) {
	// NVFP4 always uses groups of 16; prequantized imports may omit the field.
	if quant == nil || !strings.EqualFold(quant.QuantType, "nvfp4") || (quant.GroupSize != 0 && quant.GroupSize != 16) {
		return nil, errHostPLEUnsupported
	}
	shard, err := readHostPLEShardLayout(path, name, rowWidth)
	if err != nil {
		return nil, err
	}
	// The layout's reader is closed by now, so the shard holds one descriptor.
	if shard.file, err = os.Open(path); err != nil {
		return nil, err
	}
	return shard, nil
}

// readHostPLEShardLayout reads where a shard's weight and scale rows start,
// and their shapes, from the safetensors header.
func readHostPLEShardLayout(path, name string, rowWidth int) (*hostPLEShard, error) {
	extractor, err := safetensors.OpenForExtraction(path)
	if err != nil {
		return nil, err
	}
	defer extractor.Close()
	weight, err := extractor.GetTensor(name)
	if err != nil {
		return nil, err
	}
	scale, err := extractor.GetTensor(name + ".scale")
	if err != nil {
		return nil, err
	}
	if weight.Dtype != "U32" || len(weight.Shape) != 2 || weight.Shape[0] <= 0 || int64(weight.Shape[1])*8 != int64(rowWidth) {
		return nil, fmt.Errorf("weight has dtype=%s shape=%v, want U32 [rows,%d]", weight.Dtype, weight.Shape, rowWidth/8)
	}
	if scale.Dtype != "U8" || len(scale.Shape) != 2 || scale.Shape[0] != weight.Shape[0] || int64(scale.Shape[1])*16 != int64(rowWidth) {
		return nil, fmt.Errorf("scale has dtype=%s shape=%v, want U8 [%d,%d]", scale.Dtype, scale.Shape, weight.Shape[0], rowWidth/16)
	}
	globalScale, err := readHostGlobalScale(extractor, name)
	if err != nil {
		return nil, err
	}
	return &hostPLEShard{
		weightStart:   weight.Offset(),
		scaleStart:    scale.Offset(),
		rows:          int(weight.Shape[0]),
		weightColumns: int(weight.Shape[1]),
		scaleColumns:  int(scale.Shape[1]),
		globalScale:   globalScale,
	}, nil
}

func readHostGlobalScale(extractor *safetensors.TensorExtractor, name string) (float32, error) {
	if !slices.Contains(extractor.ListTensors(), name+".global_scale") {
		return 0, nil
	}
	entry, err := extractor.GetTensor(name + ".global_scale")
	if err != nil {
		return 0, err
	}
	scalar := true
	for _, dim := range entry.Shape {
		scalar = scalar && dim == 1
	}
	if entry.Dtype != "F32" || !scalar || entry.Size != 4 {
		return 0, fmt.Errorf("global scale has dtype=%s shape=%v, want scalar F32", entry.Dtype, entry.Shape)
	}
	var data [4]byte
	if _, err := io.ReadFull(entry.Reader(), data[:]); err != nil {
		return 0, err
	}
	value := math.Float32frombits(binary.LittleEndian.Uint32(data[:])) * mlx.Nvfp4MaxProduct
	if !(value > 0) || math.IsInf(float64(value), 0) {
		return 0, fmt.Errorf("global scale is not finite and positive")
	}
	return value, nil
}

func closeHostPLETables(tables map[string]*hostPLETable) error {
	var first error
	for _, table := range tables {
		if err := table.close(); err != nil && first == nil {
			first = err
		}
	}
	return first
}

func (t *hostPLETable) close() error {
	// A stage can outlive its forward (a pre-stage no forward adopts); its
	// readers index the shards, so they must finish before the shards close.
	t.stages.Wait()
	var first error
	for _, shard := range t.shards {
		if shard != nil {
			if err := shard.close(); err != nil && first == nil {
				first = err
			}
		}
	}
	t.shards = nil
	return first
}

func (s *hostPLEShard) close() error {
	if s.file == nil {
		return nil
	}
	err := s.file.Close()
	s.file = nil
	return err
}
