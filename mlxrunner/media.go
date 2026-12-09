package mlxrunner

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/fnv"
	"log/slog"
	"regexp"
	"slices"
	"strconv"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model"
)

var imgTagPattern = regexp.MustCompile(`\[img-(\d+)\]`)

// mediaItem is one media occurrence in a request's token stream: the
// absolute position and length of its placeholder expansion, its trie-key
// fold value, and the prepared item.
type mediaItem struct {
	pos    int
	length int
	fold   uint32
	item   *model.PreparedItem
	digest [32]byte // persistent reuse must not rely on the short trie fold
}

func persistentMediaDigest(data []byte, dims []int) [32]byte {
	h := sha256.New()
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], uint64(len(data)))
	h.Write(b[:])
	h.Write(data)
	for _, d := range dims {
		binary.LittleEndian.PutUint64(b[:], uint64(d))
		h.Write(b[:])
	}
	var digest [32]byte
	copy(digest[:], h.Sum(nil))
	return digest
}

// foldValue derives the trie-key substitute for a media item: a hash of the
// raw bytes and the preprocessing dims (which pin the feature geometry for
// given bytes), with bit 31 forced so it can never equal a token ID.
func foldValue(data []byte, dims []int) uint32 {
	h := fnv.New64a()
	h.Write(data)
	var b [8]byte
	for _, d := range dims {
		binary.LittleEndian.PutUint64(b[:], uint64(d))
		h.Write(b[:])
	}
	sum := h.Sum64()
	return (uint32(sum>>32) ^ uint32(sum)) | 1<<31
}

// requestMedia manages one request's media features: encoded on first
// use, released when the expansion is fully evaluated. A nil
// *requestMedia is a text-only request; every method is nil-safe.
type requestMedia struct {
	model model.MediaModel
	items []mediaItem

	// manifest is the request-scoped batch view of items; Features is
	// toggled in place so every batch shares the same slice.
	manifest  []batch.MediaItem
	features  []*mlx.Array // parallel to items; nil until encoded
	scope     *mlx.Scope
	grounding model.GroundingState // owns document-mode features; this view borrows them

	// layout is the request's one-row Batch.Layout, shared by every batch
	// like the manifest; nil when the model returned no layout.
	layout []any
}

func (r *Runner) openMedia(request request) *requestMedia {
	if len(request.MediaItems) == 0 && request.Layout == nil {
		return nil
	}
	m := &requestMedia{
		items:    request.MediaItems,
		manifest: make([]batch.MediaItem, len(request.MediaItems)),
		features: make([]*mlx.Array, len(request.MediaItems)),
		scope:    mlx.NewScope(),
	}
	if len(request.MediaItems) > 0 {
		m.model = r.Model.(model.MediaModel)
	}
	if request.Layout != nil {
		m.layout = []any{request.Layout}
	}
	for i, item := range m.items {
		m.manifest[i] = batch.MediaItem{Pos: item.pos, Opaque: item.item.Opaque}
	}
	return m
}

// rowLayout returns the request's per-row Batch.Layout value.
func (m *requestMedia) rowLayout() []any {
	if m == nil {
		return nil
	}
	return m.layout
}

func (item *mediaItem) atomic() bool { return !item.item.Causal }

// extendChunk keeps a chunk from ending strictly inside an atomic
// expansion: cut before one starting inside the chunk, else grow to its
// end, clipped to the caller's prefill boundary.
func (m *requestMedia) extendChunk(pos, n, limit int) int {
	if m == nil {
		return n
	}
	return extendMediaChunk(m.items, pos, n, limit)
}

func extendMediaChunk(items []mediaItem, pos, n, limit int) int {
	end := pos + n
	for i := range items {
		item := &items[i]
		if !item.atomic() {
			continue
		}
		if item.pos < end && end < item.pos+item.length {
			if item.pos > pos {
				return item.pos - pos
			}
			return min(item.pos+item.length, limit) - pos
		}
	}
	return n
}

// batchMedia returns the manifest for chunk [pos, pos+n), encoding and
// holding each item's features on first overlap; nothing evaluates here —
// the consuming forward pulls the encoder.
// overlaps reports whether any media item touches tokens [pos, pos+n).
func (m *requestMedia) overlaps(pos, n int) bool {
	if m == nil {
		return false
	}
	for _, item := range m.items {
		if item.pos < pos+n && item.pos+item.length > pos {
			return true
		}
	}
	return false
}

func (m *requestMedia) batchMedia(pos, n int) []batch.MediaItem {
	if m == nil {
		return nil
	}
	for i, item := range m.items {
		if item.pos >= pos+n || item.pos+item.length <= pos {
			continue
		}
		if m.features[i] == nil {
			m.features[i] = mlx.ScopedArrays(func() []*mlx.Array {
				data := mlx.FromValues(item.item.MediaData, item.item.Dims...)
				if m.grounding != nil {
					return []*mlx.Array{m.grounding.EncodeMedia(item.item, data)}
				}
				return []*mlx.Array{m.model.EncodeMedia(item.item, data)}
			})[0]
			if m.grounding == nil {
				m.scope.Attach(m.features[i])
			}
			// The upload copied the pixels; free them here — release never
			// passes the end of an expansion reaching the prompt's last token.
			item.item.MediaData = nil
		}
		m.manifest[i].Features = m.features[i]
	}
	return m.manifest
}

// free frees what items fully evaluated or restored at position pos no
// longer need: the held features and the preprocessed pixel buffer.
func (m *requestMedia) free(pos int) {
	if m == nil {
		return
	}
	for i, item := range m.items {
		if item.pos+item.length <= pos {
			item.item.MediaData = nil
			if m.features[i] != nil {
				if m.grounding == nil {
					m.scope.Discard(m.features[i])
				}
				m.features[i] = nil
				m.manifest[i].Features = nil
			}
		}
	}
}

// close frees whatever remains when the pipeline exits.
func (m *requestMedia) close() {
	if m == nil {
		return
	}
	for i := range m.features {
		m.features[i] = nil
		m.manifest[i].Features = nil
	}
	m.scope.Close()
}

// expandMedia tokenizes the [img-N]-tagged prompt into segments, expands
// them in a single PrepareMedia call, and validates the authored items
// before keying cache identity on them.
func (r *Runner) expandMedia(mm model.MediaModel, prompt string, media []llm.MediaData) (*model.PreparedRequest, []mediaItem, error) {
	// A renderer can identify the genuine attachments even when text contains
	// identical tags. Raw prompts use every indexed tag as before.
	positioned := slices.ContainsFunc(media, func(m llm.MediaData) bool { return len(m.TagOffsets) > 0 })
	references := make([]int, len(media))
	var segments []model.Segment
	start := 0
	for _, match := range imgTagPattern.FindAllStringSubmatchIndex(prompt, -1) {
		id, _ := strconv.Atoi(prompt[match[2]:match[3]])
		idx := slices.IndexFunc(media, func(m llm.MediaData) bool { return m.ID == id })
		if positioned {
			if idx < 0 {
				continue
			}
			if _, ok := slices.BinarySearch(media[idx].TagOffsets, match[0]); !ok {
				continue
			}
		} else if idx < 0 {
			return nil, nil, fmt.Errorf("invalid image index: %d", id)
		}

		tokens := r.Tokenizer.Encode(prompt[start:match[0]], len(segments) == 0 && r.Tokenizer.AddBOS())
		segments = append(segments, model.Segment{Tokens: tokens}, model.Segment{Kind: string(media[idx].Kind), Data: media[idx].Data})
		references[idx]++
		start = match[1]
	}
	tokens := r.Tokenizer.Encode(prompt[start:], len(segments) == 0 && r.Tokenizer.AddBOS())
	segments = append(segments, model.Segment{Tokens: tokens})

	for j, m := range media {
		if positioned && references[j] != len(m.TagOffsets) {
			return nil, nil, fmt.Errorf("invalid prompt offsets for image %d", m.ID)
		}
		if references[j] == 0 {
			slog.Warn("media not referenced by prompt", "id", m.ID)
		}
	}

	prepared, err := mm.PrepareMedia(segments)
	if err != nil {
		return nil, nil, err
	}
	items, err := bindItems(prepared, segments)
	if err != nil {
		return nil, nil, err
	}
	return prepared, items, nil
}

// bindItems validates the authored ranges before cache identity is keyed
// on them and binds each item to its source segment's bytes.
func bindItems(prepared *model.PreparedRequest, segments []model.Segment) ([]mediaItem, error) {
	covered := make([]bool, len(segments))
	items := make([]mediaItem, 0, len(prepared.Items))
	end := 0
	for i := range prepared.Items {
		item := &prepared.Items[i]
		rg := item.Range
		if rg[0] < end || rg[1] <= rg[0] || rg[1] > len(prepared.Tokens) {
			return nil, fmt.Errorf("media expansion has invalid range %v", rg)
		}
		if item.Source < 0 || item.Source >= len(segments) || segments[item.Source].Data == nil {
			return nil, fmt.Errorf("media expansion references non-media segment %d", item.Source)
		}
		covered[item.Source] = true
		end = rg[1]

		items = append(items, mediaItem{
			pos:    rg[0],
			length: rg[1] - rg[0],
			fold:   foldValue(segments[item.Source].Data, item.Dims),
			item:   item,
			digest: persistentMediaDigest(segments[item.Source].Data, item.Dims),
		})
	}
	for s, seg := range segments {
		if seg.Data != nil && !covered[s] {
			return nil, errors.New("media expansion produced no tokens")
		}
	}
	return items, nil
}
