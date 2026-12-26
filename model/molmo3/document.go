package molmo3

import (
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
)

// GroundingPoint is one resolved (patch, subpatch, location) selection.
type GroundingPoint struct{ Patch, Subpatch, Location int }

// Document is the reference-compatible output document, without live model state.
type Document struct {
	Text       string           `json:"text"`
	MultiModal []map[string]any `json:"multi_modal"`
	Type       string           `json:"type"`
}

// DocumentImage describes an original still image and its local patch layout.
type DocumentImage struct {
	Width, Height     int
	TokenPooling      []int32
	TokenPoolingShape [2]int
	Mapping           []int32
	MappingShape      [2]int
	NumGlobalTokens   int
}

// DocumentMaskScores contains row-major [tokens, subpatches, locations] scores.
type DocumentMaskScores struct {
	Values []float32
	Shape  [3]int
}

// DocumentGrounding holds request-owned selections, never serialized in Document.
type DocumentGrounding struct {
	Points      []GroundingPoint
	MaskAnchors []int
	MaskScores  []DocumentMaskScores
	NoPoint     *float64
}

// DocumentDecodeOptions identifies answers cut off before a stop token.
type DocumentDecodeOptions struct{ Truncated bool }

// DecodeDocument resolves still-image point, trace and segmentation tags. It
// preserves generation order and reference element defaults, including extended
// element text. Selection counts and geometry are checked rather than clamped.
func DecodeDocument(answer string, grounding *DocumentGrounding, images []DocumentImage, options DocumentDecodeOptions) (*Document, error) {
	droppedPoints, droppedMasks := 0, 0
	if options.Truncated {
		// Discard only the unfinished tag and the selections attributable to it.
		cut := len(answer)
		for _, kind := range []string{"points", "trace", "seg"} {
			at := strings.LastIndex(answer, `<`+kind+` coords="`)
			if at >= 0 && !strings.Contains(answer[at:], `</`+kind+`>`) && !strings.Contains(answer[at:], `"/>`) {
				cut = min(cut, at)
			}
		}
		droppedPoints = strings.Count(answer[cut:], "<|POINT_LOC|>")
		droppedMasks = strings.Count(answer[cut:], "<|SEG_MASK|>")
		answer = answer[:cut]
	}
	doc := &Document{Text: answer, MultiModal: []map[string]any{}, Type: "text"}
	if grounding == nil {
		grounding = &DocumentGrounding{}
	}
	if grounding.NoPoint != nil && (math.IsNaN(*grounding.NoPoint) || *grounding.NoPoint < 0 || *grounding.NoPoint > 1) {
		return nil, fmt.Errorf("molmo3: invalid no-point probability")
	}
	totalTokens, err := validateDocumentImages(images)
	if err != nil {
		return nil, err
	}
	pointAt, maskAt, on := 0, 0, 0
	checked := 0
	var text strings.Builder
	for _, tag := range documentTagRE.FindAllStringSubmatchIndex(answer, -1) {
		if documentTokenRE.MatchString(answer[checked:tag[0]]) {
			return nil, fmt.Errorf("molmo3: orphan grounding token")
		}
		checked = tag[1]
		kind, coords := answer[tag[2]:tag[3]], answer[tag[4]:tag[5]]
		pattern := documentPointCoordsRE
		if kind == "seg" {
			pattern = documentMaskCoordsRE
		}
		if !pattern.MatchString(coords) {
			return nil, fmt.Errorf("molmo3: malformed %s coordinates", kind)
		}
		label := ""
		if tag[6] >= 0 {
			label = answer[tag[6]:tag[7]]
		}
		coordinates := []map[string]any{}
		extended := coords
		for _, block := range documentPointBlockRE.FindAllString(coords, -1) {
			if _, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(block, documentPointBlock))); err != nil {
				return nil, fmt.Errorf("molmo3: point label index: %w", err)
			}
			if pointAt >= len(grounding.Points) {
				return nil, fmt.Errorf("molmo3: missing point selection")
			}
			point := grounding.Points[pointAt]
			coordinate, err := documentPointCoordinate(point, images)
			if err != nil {
				return nil, err
			}
			coordinates = append(coordinates, coordinate)
			replacement := fmt.Sprintf("<|PATCH_%d|><|SUBPATCH_%d|><|LOC_%d|>", point.Patch, point.Subpatch, point.Location)
			extended = strings.Replace(extended, block, replacement+strings.TrimPrefix(block, documentPointBlock), 1)
			pointAt++
		}
		element := map[string]any{"coordinates": coordinates, "label": nil, "scale": nil, "clip_points": false, "format_as": nil, "corresponding": "none", "confidence": nil, "fov": nil, "measurable": nil, "ordered": kind == "trace", "type": "points"}
		marker := "points"
		if kind == "seg" {
			var masks []map[string]any
			var ids []int
			for range strings.Count(coords, documentMaskBlock) {
				if maskAt >= len(grounding.MaskScores) || maskAt >= len(grounding.MaskAnchors) {
					return nil, fmt.Errorf("molmo3: missing mask selection")
				}
				anchor := grounding.MaskAnchors[maskAt]
				if grounding.MaskScores[maskAt].Shape[0] != totalTokens {
					return nil, fmt.Errorf("molmo3: mask score token count does not match images")
				}
				imageIndex, offset, err := documentImageOfToken(anchor, images)
				if err != nil {
					return nil, err
				}
				mask, err := documentDecodeMask(grounding.MaskScores[maskAt], offset, images[imageIndex])
				if err != nil {
					return nil, err
				}
				masks = append(masks, documentMaskRLE(mask))
				ids = append(ids, imageIndex)
				extended = strings.Replace(extended, documentMaskBlock, fmt.Sprintf("<|PATCH_%d|><|MASK|>", anchor), 1)
				maskAt++
			}
			if len(masks) == 0 {
				continue
			}
			element = map[string]any{"masks": masks, "annotation_image_size": nil, "label": nil, "mm_ids": nil, "confidence": nil, "type": "segmentation"}
			if len(images) > 1 {
				element["mm_ids"] = ids
			}
			marker = "seg"
		} else if len(coordinates) == 0 {
			continue
		}
		extended = strings.ReplaceAll(extended, documentPointPatch, "<|PATCH_32768|>")
		if label != "" {
			element["label"] = label
		}
		if kind == "trace" {
			element["format_as"] = "trace"
		}
		if len(doc.MultiModal) == 0 && grounding.NoPoint != nil {
			element["confidence"] = 1 - *grounding.NoPoint
		}
		element["grounding_id"] = len(doc.MultiModal) + 1
		element["text"] = strings.Replace(answer[tag[0]:tag[1]], coords, extended, 1)
		text.WriteString(answer[on:tag[0]])
		fmt.Fprintf(&text, `<%s id="%d">%s</%s>`, marker, len(doc.MultiModal)+1, label, marker)
		on = tag[1]
		doc.MultiModal = append(doc.MultiModal, element)
	}
	if documentTokenRE.MatchString(answer[checked:]) {
		return nil, fmt.Errorf("molmo3: orphan grounding token")
	}
	if len(grounding.Points) < pointAt || len(grounding.Points)-pointAt > droppedPoints || len(grounding.MaskAnchors) < maskAt || len(grounding.MaskAnchors)-maskAt > droppedMasks || len(grounding.MaskScores) != len(grounding.MaskAnchors) {
		return nil, fmt.Errorf("molmo3: grounding selection counts do not match output")
	}
	text.WriteString(answer[on:])
	doc.Text = text.String()
	return doc, nil
}

const documentPointPatch = "<|POINT_PATCH|>"

// documentMaskRLE encodes a nonempty rectangular mask in COCO column-major order.
func documentMaskRLE(mask [][]bool) map[string]any {
	h, w := len(mask), len(mask[0])
	runs := []int{}
	previous, run := false, 0
	for x := range w {
		for y := range h {
			if mask[y][x] != previous {
				runs = append(runs, run)
				run = 0
				previous = mask[y][x]
			}
			run++
		}
	}
	runs = append(runs, run)
	var counts strings.Builder
	for i, value := range runs {
		if i > 2 {
			value -= runs[i-2]
		}
		for {
			c := value & 31
			value >>= 5
			more := value != 0
			if c&16 != 0 {
				more = value != -1
			}
			if more {
				c |= 32
			}
			counts.WriteByte(byte(c + 48))
			if !more {
				break
			}
		}
	}
	return map[string]any{"size": []int{h, w}, "counts": counts.String()}
}

const (
	documentPointBlock = documentPointPatch + "<|POINT_SUBPATCH|><|POINT_LOC|>"
	documentMaskBlock  = documentPointPatch + "<|SEG_MASK|>"
)

var (
	documentTagRE         = regexp.MustCompile(`(?s)<(points|trace|seg) coords="([^"]+)"(?:/>|>(?:([^<]*)</(?:points?|trace|seg)>)?)`)
	documentPointBlockRE  = regexp.MustCompile(regexp.QuoteMeta(documentPointBlock) + ` ?[0-9]+`)
	documentPointCoordsRE = regexp.MustCompile(`^\s*(?:` + regexp.QuoteMeta(documentPointBlock) + ` ?[0-9]+\s*)*(?:` + regexp.QuoteMeta(documentPointPatch) + `)?\s*$`)
	documentMaskCoordsRE  = regexp.MustCompile(`^\s*(?:` + regexp.QuoteMeta(documentMaskBlock) + `\s*)*(?:` + regexp.QuoteMeta(documentPointPatch) + `)?\s*$`)
	documentTokenRE       = regexp.MustCompile(`<\|(?:POINT_PATCH|POINT_SUBPATCH|POINT_LOC|SEG_MASK|CENTER_PATCH|CORRESPONDING_PATCH)\|>`)
)

func validateDocumentImages(images []DocumentImage) (int, error) {
	total := 0
	for i, image := range images {
		ph, pw := image.MappingShape[0], image.MappingShape[1]
		nt, ns := image.TokenPoolingShape[0], image.TokenPoolingShape[1]
		if image.Width <= 0 || image.Height <= 0 || image.Width > math.MaxInt/image.Height || image.Width > math.MaxInt/32 || image.Height > math.MaxInt/32 {
			return 0, fmt.Errorf("molmo3: image %d has invalid dimensions", i)
		}
		if nt <= 0 || ns != 4 || len(image.TokenPooling)%4 != 0 || len(image.TokenPooling)/4 != nt || nt > math.MaxInt-total {
			return 0, fmt.Errorf("molmo3: image %d has invalid token pooling shape", i)
		}
		if ph <= 0 || pw <= 0 || ph > math.MaxInt/pw || ph*pw != len(image.Mapping) || len(image.Mapping) > math.MaxInt/64 {
			return 0, fmt.Errorf("molmo3: image %d has invalid mapping shape", i)
		}
		if image.NumGlobalTokens < 0 || image.NumGlobalTokens > nt || ((ph+1)/2)*((pw+1)/2) != nt-image.NumGlobalTokens {
			return 0, fmt.Errorf("molmo3: image %d has invalid global token geometry", i)
		}
		seen := make(map[int32]bool, len(image.Mapping))
		for _, v := range image.Mapping {
			if v < 0 || seen[v] {
				return 0, fmt.Errorf("molmo3: image %d has invalid mapping index %d", i, v)
			}
			seen[v] = true
		}
		for _, v := range image.TokenPooling {
			if v < -1 {
				return 0, fmt.Errorf("molmo3: image %d has invalid pooling index %d", i, v)
			}
		}
		total += nt
	}
	return total, nil
}

func documentPointCoordinate(point GroundingPoint, images []DocumentImage) (map[string]any, error) {
	token := point.Patch
	for i, image := range images {
		if token >= image.TokenPoolingShape[0] {
			token -= image.TokenPoolingShape[0]
			continue
		}
		if token < 0 || point.Subpatch < 0 || point.Subpatch >= image.TokenPoolingShape[1] || point.Location < 0 || point.Location >= 16 {
			break
		}
		at := token*image.TokenPoolingShape[1] + point.Subpatch
		if at >= len(image.TokenPooling) {
			break
		}
		patch := image.TokenPooling[at]
		for j, value := range image.Mapping {
			if value != patch {
				continue
			}
			x := (float64(j%image.MappingShape[1]) + (float64(point.Location/4)+0.5)/4) / float64(image.MappingShape[1]) * float64(image.Width)
			y := (float64(j/image.MappingShape[1]) + (float64(point.Location%4)+0.5)/4) / float64(image.MappingShape[0]) * float64(image.Height)
			return map[string]any{"mm_ix": i, "x": x, "y": y, "x_norm": x / float64(image.Width), "y_norm": y / float64(image.Height)}, nil
		}
		break
	}
	return nil, fmt.Errorf("molmo3: invalid point selection %d/%d/%d", point.Patch, point.Subpatch, point.Location)
}

func documentImageOfToken(token int, images []DocumentImage) (int, int, error) {
	offset := 0
	for i, image := range images {
		if token >= offset && token-offset < image.TokenPoolingShape[0] {
			return i, offset, nil
		}
		offset += image.TokenPoolingShape[0]
	}
	return 0, 0, fmt.Errorf("molmo3: invalid mask anchor %d", token)
}

func documentDecodeMask(scores DocumentMaskScores, offset int, image DocumentImage) ([][]bool, error) {
	if scores.Shape[0] <= 0 || scores.Shape[1] != 4 || scores.Shape[2] != 16 || len(scores.Values)/64 != scores.Shape[0] || len(scores.Values)%64 != 0 {
		return nil, fmt.Errorf("molmo3: incompatible mask score shape %v", scores.Shape)
	}
	for _, v := range scores.Values {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("molmo3: non-finite mask score")
		}
	}
	ph, pw := image.MappingShape[0], image.MappingShape[1]
	gh, gw := (ph+1)/2, (pw+1)/2
	lo := offset + image.NumGlobalTokens
	if lo < 0 || gh*gw > scores.Shape[0]-lo {
		return nil, fmt.Errorf("molmo3: mask scores do not cover image geometry")
	}
	srcH, srcW := ph*4, pw*4
	raster := make([]float32, srcH*srcW)
	for y := range srcH {
		for x := range srcW {
			token := lo + (y/8)*gw + x/8
			subpatch := (y/4%2)*2 + x/4%2
			raster[y*srcW+x] = scores.Values[token*64+subpatch*16+(y%4)*4+x%4]
		}
	}
	// Unlike the RGB image resize, the reference mask kernel rounds each
	// weighted product before addition. Do not fuse or widen these operations.
	blend := func(a, b, w float32) float32 { return float32(float32((1-w)*a) + float32(w*b)) }
	xs, ys := bilinearAxis(srcW, image.Width), bilinearAxis(srcH, image.Height)
	mask := make([][]bool, image.Height)
	for y, ya := range ys {
		mask[y] = make([]bool, image.Width)
		for x, xa := range xs {
			top := blend(raster[ya.lo*srcW+xa.lo], raster[ya.lo*srcW+xa.hi], xa.w1)
			bottom := blend(raster[ya.hi*srcW+xa.lo], raster[ya.hi*srcW+xa.hi], xa.w1)
			mask[y][x] = blend(top, bottom, ya.w1) > 0.5
		}
	}
	return mask, nil
}
