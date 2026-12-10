package molmo3

import (
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"
)

func assertDocumentJSON(t *testing.T, got *Document, want string) {
	t.Helper()
	data, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	var actual, expected any
	if err := json.Unmarshal(data, &actual); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal([]byte(want), &expected); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(actual, expected) {
		t.Fatalf("document = %s\nwant %s", data, want)
	}
}

func TestDocumentPlainProse(t *testing.T) {
	for _, answer := range []string{"", "A café <b>here</b>.\n"} {
		doc, err := DecodeDocument(answer, nil, nil, DocumentDecodeOptions{})
		if err != nil {
			t.Fatal(err)
		}
		text, _ := json.Marshal(answer)
		assertDocumentJSON(t, doc, `{"text":`+string(text)+`,"multi_modal":[],"type":"text"}`)
	}
}

const (
	testPatch = "<|POINT_PATCH|>"
	testBlock = testPatch + "<|POINT_SUBPATCH|><|POINT_LOC|>"
)

func TestDocumentCoordinateWhitespace(t *testing.T) {
	for _, mask := range []bool{false, true} {
		t.Run(fmt.Sprint(mask), func(t *testing.T) {
			im := testDocumentImage()
			im.Width, im.Height = 3, 2
			g := &DocumentGrounding{Points: []GroundingPoint{{1, 3, 6}, {1, 0, 0}}}
			raw := `<points coords=" ` + testBlock + ` 1 ` + testBlock + `2` + testPatch + ` ">dots</points>`
			want := `<points coords=" <|PATCH_1|><|SUBPATCH_3|><|LOC_6|> 1 <|PATCH_1|><|SUBPATCH_0|><|LOC_0|>2<|PATCH_32768|> ">dots</points>`
			if mask {
				g = &DocumentGrounding{MaskAnchors: []int{1}, MaskScores: []DocumentMaskScores{testMaskScores(2, 4)}}
				raw = `<seg coords="` + testPatch + `<|SEG_MASK|> ` + testPatch + ` ">blob</seg>`
				want = `<seg coords="<|PATCH_1|><|MASK|> <|PATCH_32768|> ">blob</seg>`
			}
			doc, err := DecodeDocument(raw, g, []DocumentImage{im}, DocumentDecodeOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if len(doc.MultiModal) != 1 || doc.MultiModal[0]["text"] != want {
				t.Fatalf("extended text = %+v, want %s", doc.MultiModal, want)
			}
		})
	}
}

func TestDocumentTruncated(t *testing.T) {
	complete := `<points coords="` + testBlock + `1` + testPatch + `">dot</points>`
	for _, tail := range []string{`<points coords="` + testBlock + `1`, `<trace coords="` + testBlock + `1`, `<seg coords="` + testPatch + `<|SEG_MASK|>`} {
		t.Run(tail, func(t *testing.T) {
			g := &DocumentGrounding{Points: []GroundingPoint{{1, 3, 6}}}
			if strings.Contains(tail, "SEG_MASK") {
				g.MaskAnchors = []int{1}
				g.MaskScores = []DocumentMaskScores{testMaskScores(2, 2)}
			} else {
				g.Points = append(g.Points, GroundingPoint{1, 0, 0})
			}
			doc, err := DecodeDocument(complete+" kept "+tail, g, []DocumentImage{testDocumentImage()}, DocumentDecodeOptions{Truncated: true})
			if err != nil {
				t.Fatal(err)
			}
			if doc.Text != `<points id="1">dot</points> kept ` || len(doc.MultiModal) != 1 {
				t.Fatalf("truncated document = %+v", doc)
			}
		})
	}
	doc, err := DecodeDocument(`kept <points coords="`+testBlock+`1`, &DocumentGrounding{Points: []GroundingPoint{{1, 0, 0}}}, []DocumentImage{testDocumentImage()}, DocumentDecodeOptions{Truncated: true})
	if err != nil {
		t.Fatal(err)
	}
	assertDocumentJSON(t, doc, `{"text":"kept ","multi_modal":[],"type":"text"}`)
}

func TestDocumentMalformedGrounding(t *testing.T) {
	valid := `<points coords="` + testBlock + `1` + testPatch + `">dot</points>`
	seg := `<seg coords="` + testPatch + `<|SEG_MASK|>` + testPatch + `">blob</seg>`
	for _, tc := range []struct {
		name   string
		change func(*string, **DocumentGrounding, *[]DocumentImage)
	}{
		{"missing_point", func(_ *string, g **DocumentGrounding, _ *[]DocumentImage) { (*g).Points = nil }},
		{"nil_grounding", func(_ *string, g **DocumentGrounding, _ *[]DocumentImage) { *g = nil }},
		{"extra_point", func(_ *string, g **DocumentGrounding, _ *[]DocumentImage) {
			(*g).Points = append((*g).Points, GroundingPoint{1, 0, 0})
		}},
		{"no_images", func(_ *string, _ **DocumentGrounding, im *[]DocumentImage) { *im = nil }},
		{"orphan_location", func(s *string, _ **DocumentGrounding, _ *[]DocumentImage) { *s = "<|POINT_LOC|>" }},
		{"orphan_patch", func(s *string, _ **DocumentGrounding, _ *[]DocumentImage) { *s = testPatch }},
		{"orphan_subpatch", func(s *string, _ **DocumentGrounding, _ *[]DocumentImage) { *s = "<|POINT_SUBPATCH|>" }},
		{"orphan_mask", func(s *string, _ **DocumentGrounding, _ *[]DocumentImage) { *s = "<|SEG_MASK|>" }},
		{"missing_subpatch", func(s *string, _ **DocumentGrounding, _ *[]DocumentImage) {
			*s = strings.Replace(*s, "<|POINT_SUBPATCH|>", "", 1)
		}},
		{"missing_patch", func(s *string, _ **DocumentGrounding, _ *[]DocumentImage) { *s = strings.Replace(*s, testPatch, "", 1) }},
		{"missing_id", func(s *string, _ **DocumentGrounding, _ *[]DocumentImage) { *s = strings.Replace(*s, "1", "", 1) }},
		{"id_overflow", func(s *string, _ **DocumentGrounding, _ *[]DocumentImage) {
			*s = strings.Replace(*s, "1", strings.Repeat("9", 40), 1)
		}},
		{"double_terminator", func(s *string, _ **DocumentGrounding, _ *[]DocumentImage) {
			*s = strings.Replace(*s, `">`, testPatch+`">`, 1)
		}},
		{"extra_mask_anchor", func(_ *string, g **DocumentGrounding, _ *[]DocumentImage) { (*g).MaskAnchors = []int{1} }},
		{"negative_patch", func(_ *string, g **DocumentGrounding, _ *[]DocumentImage) { (*g).Points[0].Patch = -1 }},
		{"patch_out_of_range", func(_ *string, g **DocumentGrounding, _ *[]DocumentImage) { (*g).Points[0].Patch = 2 }},
		{"low_resolution_point", func(_ *string, g **DocumentGrounding, _ *[]DocumentImage) { (*g).Points[0].Patch = 0 }},
		{"negative_subpatch", func(_ *string, g **DocumentGrounding, _ *[]DocumentImage) { (*g).Points[0].Subpatch = -1 }},
		{"subpatch_out_of_range", func(_ *string, g **DocumentGrounding, _ *[]DocumentImage) { (*g).Points[0].Subpatch = 4 }},
		{"negative_location", func(_ *string, g **DocumentGrounding, _ *[]DocumentImage) { (*g).Points[0].Location = -1 }},
		{"location_out_of_range", func(_ *string, g **DocumentGrounding, _ *[]DocumentImage) { (*g).Points[0].Location = 16 }},
		{"padded_subpatch", func(_ *string, _ **DocumentGrounding, im *[]DocumentImage) { (*im)[0].TokenPooling[7] = -1 }},
		{"pool_shape", func(_ *string, _ **DocumentGrounding, im *[]DocumentImage) { (*im)[0].TokenPoolingShape = [2]int{2, 3} }},
		{"pool_overflow", func(_ *string, _ **DocumentGrounding, im *[]DocumentImage) {
			(*im)[0].TokenPoolingShape = [2]int{math.MaxInt, 4}
		}},
		{"mapping_shape", func(_ *string, _ **DocumentGrounding, im *[]DocumentImage) { (*im)[0].MappingShape = [2]int{1, 2} }},
		{"mapping_overflow", func(_ *string, _ **DocumentGrounding, im *[]DocumentImage) {
			(*im)[0].MappingShape = [2]int{math.MaxInt, 2}
		}},
		{"negative_mapping", func(_ *string, _ **DocumentGrounding, im *[]DocumentImage) { (*im)[0].Mapping[0] = -1 }},
		{"duplicate_mapping", func(_ *string, _ **DocumentGrounding, im *[]DocumentImage) { (*im)[0].Mapping[0] = 757 }},
		{"negative_pool_value", func(_ *string, _ **DocumentGrounding, im *[]DocumentImage) { (*im)[0].TokenPooling[0] = -2 }},
		{"negative_global", func(_ *string, _ **DocumentGrounding, im *[]DocumentImage) { (*im)[0].NumGlobalTokens = -1 }},
		{"global_geometry", func(_ *string, _ **DocumentGrounding, im *[]DocumentImage) { (*im)[0].NumGlobalTokens = 2 }},
		{"zero_width", func(_ *string, _ **DocumentGrounding, im *[]DocumentImage) { (*im)[0].Width = 0 }},
		{"size_overflow", func(_ *string, _ **DocumentGrounding, im *[]DocumentImage) { (*im)[0].Width = math.MaxInt }},
		{"confidence_nan", func(_ *string, g **DocumentGrounding, _ *[]DocumentImage) { p := math.NaN(); (*g).NoPoint = &p }},
		{"confidence_range", func(_ *string, g **DocumentGrounding, _ *[]DocumentImage) { p := 1.1; (*g).NoPoint = &p }},
		{"mask_missing_anchor", func(s *string, g **DocumentGrounding, _ *[]DocumentImage) {
			*s = seg
			*g = &DocumentGrounding{MaskScores: []DocumentMaskScores{testMaskScores(2, 2)}}
		}},
		{"mask_missing_scores", func(s *string, g **DocumentGrounding, _ *[]DocumentImage) {
			*s = seg
			*g = &DocumentGrounding{MaskAnchors: []int{1}}
		}},
		{"mask_orphan_patch", func(s *string, g **DocumentGrounding, _ *[]DocumentImage) {
			*s = strings.Replace(seg, testPatch, "", 1)
			*g = &DocumentGrounding{MaskAnchors: []int{1}, MaskScores: []DocumentMaskScores{testMaskScores(2, 2)}}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := valid
			g := &DocumentGrounding{Points: []GroundingPoint{{1, 3, 6}}}
			images := []DocumentImage{testDocumentImage()}
			tc.change(&s, &g, &images)
			doc, err := DecodeDocument(s, g, images, DocumentDecodeOptions{})
			if err == nil || doc != nil {
				t.Fatalf("malformed input accepted: doc=%+v err=%v", doc, err)
			}
		})
	}
}

func TestDocumentMalformedMask(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(*DocumentGrounding)
	}{
		{"negative_anchor", func(g *DocumentGrounding) { g.MaskAnchors[0] = -1 }},
		{"anchor_out_of_range", func(g *DocumentGrounding) { g.MaskAnchors[0] = 2 }},
		{"extra_scores", func(g *DocumentGrounding) { g.MaskScores = append(g.MaskScores, testMaskScores(2, 2)) }},
		{"extra_anchors", func(g *DocumentGrounding) { g.MaskAnchors = append(g.MaskAnchors, 1) }},
		{"score_shape", func(g *DocumentGrounding) { g.MaskScores[0].Shape = [3]int{2, 4, 15} }},
		{"score_overflow", func(g *DocumentGrounding) { g.MaskScores[0].Shape = [3]int{math.MaxInt, 4, 16} }},
		{"score_length", func(g *DocumentGrounding) { g.MaskScores[0].Values = g.MaskScores[0].Values[:127] }},
		{"missing_image_rows", func(g *DocumentGrounding) { g.MaskScores[0] = testMaskScores(1, 2) }},
		{"extra_image_rows", func(g *DocumentGrounding) { g.MaskScores[0] = testMaskScores(3, 2) }},
		{"score_nan", func(g *DocumentGrounding) { g.MaskScores[0].Values[70] = float32(math.NaN()) }},
		{"score_infinite", func(g *DocumentGrounding) { g.MaskScores[0].Values[70] = float32(math.Inf(1)) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := &DocumentGrounding{MaskAnchors: []int{1}, MaskScores: []DocumentMaskScores{testMaskScores(2, 2)}}
			tc.change(g)
			doc, err := DecodeDocument(`<seg coords="`+testPatch+`<|SEG_MASK|>`+testPatch+`">blob</seg>`, g, []DocumentImage{testDocumentImage()}, DocumentDecodeOptions{})
			if err == nil || doc != nil {
				t.Fatalf("malformed mask accepted: %+v, %v", doc, err)
			}
		})
	}
}

func testMaskScores(tokens, highSubpatches int) DocumentMaskScores {
	s := DocumentMaskScores{Shape: [3]int{tokens, 4, 16}, Values: make([]float32, tokens*64)}
	for i := range s.Values {
		s.Values[i] = 0.1
		if i/16%4 < highSubpatches {
			s.Values[i] = 0.9
		}
	}
	return s
}

func TestDocumentMixedFirstConfidence(t *testing.T) {
	im := testDocumentImage()
	im.Width, im.Height = 3, 2
	p := 0.125
	g := &DocumentGrounding{Points: []GroundingPoint{{1, 3, 6}}, MaskAnchors: []int{1}, MaskScores: []DocumentMaskScores{testMaskScores(2, 4)}, NoPoint: &p}
	raw := `<points coords="` + testPatch + `">none</points> <seg coords="` + testPatch + `<|SEG_MASK|>` + testPatch + `">blob</seg> <points coords="` + testBlock + `1` + testPatch + `">dot</points>`
	doc, err := DecodeDocument(raw, g, []DocumentImage{im}, DocumentDecodeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	assertDocumentJSON(t, doc, `{"text":"<points coords=\"<|POINT_PATCH|>\">none</points> <seg id=\"1\">blob</seg> <points id=\"2\">dot</points>","type":"text","multi_modal":[{"masks":[{"size":[2,3],"counts":"06"}],"annotation_image_size":null,"label":"blob","mm_ids":null,"confidence":0.875,"type":"segmentation","grounding_id":1,"text":"<seg coords=\"<|PATCH_1|><|MASK|><|PATCH_32768|>\">blob</seg>"},{"coordinates":[{"mm_ix":0,"x":2.0625,"y":1.625,"x_norm":0.6875,"y_norm":0.8125}],"label":"dot","scale":null,"clip_points":false,"format_as":null,"corresponding":"none","confidence":null,"fov":null,"measurable":null,"ordered":false,"type":"points","grounding_id":2,"text":"<points coords=\"<|PATCH_1|><|SUBPATCH_3|><|LOC_6|>1<|PATCH_32768|>\">dot</points>"}]}`)
}

func TestDocumentMaskOddOffset(t *testing.T) {
	first := testDocumentImage()
	first.Width, first.Height = 3, 2
	// Nonidentity raster IDs, odd right/bottom padding, nonzero image and global offsets.
	im := DocumentImage{Width: 7, Height: 5, MappingShape: [2]int{3, 5}, TokenPoolingShape: [2]int{7, 4}, NumGlobalTokens: 1}
	for i := range 15 {
		im.Mapping = append(im.Mapping, int32(900+i*7%15))
	}
	im.TokenPooling = []int32{0, 1, 27, 28, 900, 907, 905, 912, 914, 906, 904, 911, 913, -1, 903, -1, 910, 902, -1, -1, 909, 901, -1, -1, 908, -1, -1, -1}
	s := DocumentMaskScores{Shape: [3]int{9, 4, 16}, Values: make([]float32, 9*64)}
	for i := range s.Values {
		s.Values[i] = float32(float64((i*37+11)%101) / 100)
	}
	doc, err := DecodeDocument(`<seg coords="`+testPatch+`<|SEG_MASK|>`+testPatch+`">odd</seg>`, &DocumentGrounding{MaskAnchors: []int{3}, MaskScores: []DocumentMaskScores{s}}, []DocumentImage{first, im}, DocumentDecodeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	assertDocumentJSON(t, doc, `{"text":"<seg id=\"1\">odd</seg>","type":"text","multi_modal":[{"masks":[{"size":[5,7],"counts":"541N0O22ON0030N"}],"annotation_image_size":null,"label":"odd","mm_ids":[1],"confidence":null,"type":"segmentation","grounding_id":1,"text":"<seg coords=\"<|PATCH_3|><|MASK|><|PATCH_32768|>\">odd</seg>"}]}`)
}

func TestDocumentSegmentation(t *testing.T) {
	for _, tc := range []struct {
		name               string
		anchors            []int
		sizes              [][2]int
		rle, ids, extended string
	}{
		{"one", []int{1}, [][2]int{{3, 2}}, `[{"size":[2,3],"counts":"0110000"}]`, "null", `<|PATCH_1|><|MASK|><|PATCH_32768|>`},
		{"multiple", []int{1, 1}, [][2]int{{3, 2}}, `[{"size":[2,3],"counts":"0110000"},{"size":[2,3],"counts":"015"}]`, "null", `<|PATCH_1|><|MASK|><|PATCH_1|><|MASK|><|PATCH_32768|>`},
		{"multi_image", []int{3, 1}, [][2]int{{3, 2}, {4, 3}}, `[{"size":[3,4],"counts":"012000000"},{"size":[2,3],"counts":"015"}]`, `[1,0]`, `<|PATCH_3|><|MASK|><|PATCH_1|><|MASK|><|PATCH_32768|>`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var images []DocumentImage
			for _, size := range tc.sizes {
				im := testDocumentImage()
				im.Width, im.Height = size[0], size[1]
				images = append(images, im)
			}
			p := 0.25
			g := &DocumentGrounding{MaskAnchors: tc.anchors, NoPoint: &p}
			for i := range tc.anchors {
				g.MaskScores = append(g.MaskScores, testMaskScores(len(images)*2, 2-i))
			}
			raw := `<seg coords="` + strings.Repeat(testPatch+"<|SEG_MASK|>", len(tc.anchors)) + testPatch + `">blob</seg>`
			doc, err := DecodeDocument(raw, g, images, DocumentDecodeOptions{})
			if err != nil {
				t.Fatal(err)
			}
			extended, _ := json.Marshal(`<seg coords="` + tc.extended + `">blob</seg>`)
			assertDocumentJSON(t, doc, fmt.Sprintf(`{"text":"<seg id=\"1\">blob</seg>","type":"text","multi_modal":[{"masks":%s,"annotation_image_size":null,"label":"blob","mm_ids":%s,"confidence":0.75,"type":"segmentation","grounding_id":1,"text":%s}]}`, tc.rle, tc.ids, extended))
		})
	}
}

func TestDocumentMaskFloat32Boundary(t *testing.T) {
	im := DocumentImage{Width: 3, Height: 1, TokenPooling: []int32{729, 730, -1, -1}, TokenPoolingShape: [2]int{1, 4}, Mapping: []int32{729, 730}, MappingShape: [2]int{1, 2}}
	s := testMaskScores(1, 4)
	for _, y := range []int{1, 2} {
		s.Values[y*4+3] = 0.2
		s.Values[16+y*4] = 0.8
	}
	doc, err := DecodeDocument(`<seg coords="`+testPatch+`<|SEG_MASK|>`+testPatch+`">edge</seg>`, &DocumentGrounding{MaskAnchors: []int{0}, MaskScores: []DocumentMaskScores{s}}, []DocumentImage{im}, DocumentDecodeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	assertDocumentJSON(t, doc, `{"text":"<seg id=\"1\">edge</seg>","type":"text","multi_modal":[{"masks":[{"size":[1,3],"counts":"0110"}],"annotation_image_size":null,"label":"edge","mm_ids":null,"confidence":null,"type":"segmentation","grounding_id":1,"text":"<seg coords=\"<|PATCH_0|><|MASK|><|PATCH_32768|>\">edge</seg>"}]}`)
}

func TestDocumentRLE(t *testing.T) {
	for _, tc := range []struct {
		h, w                 int
		empty, full, checker string
	}{
		{1, 1, "1", "01", "01"}, {3, 5, "?", "0?", "0110000000000000"}, {4, 7, "l0", "0l0", "011010O10O10O10O10O10O0"},
	} {
		for mode, want := range []string{tc.empty, tc.full, tc.checker} {
			t.Run(fmt.Sprintf("%dx%d/%d", tc.h, tc.w, mode), func(t *testing.T) {
				mask := make([][]bool, tc.h)
				for y := range mask {
					mask[y] = make([]bool, tc.w)
					for x := range mask[y] {
						mask[y][x] = mode == 1 || mode == 2 && (x+y)%2 == 0
					}
				}
				rle := documentMaskRLE(mask)
				if rle["counts"] != want || !reflect.DeepEqual(rle["size"], []int{tc.h, tc.w}) {
					t.Fatalf("RLE = %v, want %q", rle, want)
				}
				if got := decodeTestRLE(t, want, tc.h, tc.w); !reflect.DeepEqual(got, mask) {
					t.Fatalf("decoded RLE = %v, want %v", got, mask)
				}
			})
		}
	}
}

// Independent COCO signed/delta varint decoder used only to check output pixels.
func decodeTestRLE(t *testing.T, s string, h, w int) [][]bool {
	t.Helper()
	var runs []int
	for at := 0; at < len(s); {
		value, shift := 0, uint(0)
		for {
			if at >= len(s) {
				t.Fatal("incomplete RLE")
			}
			c := int(s[at]) - 48
			at++
			value |= (c & 31) << shift
			shift += 5
			if c&32 == 0 {
				if c&16 != 0 {
					value |= -1 << shift
				}
				break
			}
		}
		if len(runs) > 2 {
			value += runs[len(runs)-2]
		}
		runs = append(runs, value)
	}
	mask := make([][]bool, h)
	for y := range mask {
		mask[y] = make([]bool, w)
	}
	pos := 0
	for i, n := range runs {
		if n < 0 || n > h*w-pos {
			t.Fatal("invalid RLE run")
		}
		for range n {
			mask[pos%h][pos/h] = i%2 == 1
			pos++
		}
	}
	if pos != h*w {
		t.Fatal("incomplete RLE mask")
	}
	return mask
}

// Synthetic CPU codec inputs, captured independently with molmo3-hf
// bf3b580d0f694d3851553f3974f54bbe349ce2f8; these are not model outputs.
func testDocumentImage() DocumentImage {
	return DocumentImage{Width: 80, Height: 40, TokenPooling: []int32{0, 1, 27, 28, 729, 730, 756, 757}, TokenPoolingShape: [2]int{2, 4}, Mapping: []int32{729, 730, 756, 757}, MappingShape: [2]int{2, 2}, NumGlobalTokens: 1}
}

func TestDocumentNoPoint(t *testing.T) {
	answer := `<points coords="` + testPatch + `">none</points>`
	p := 1.0
	doc, err := DecodeDocument(answer, &DocumentGrounding{NoPoint: &p}, []DocumentImage{testDocumentImage()}, DocumentDecodeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	text, _ := json.Marshal(answer)
	assertDocumentJSON(t, doc, `{"text":`+string(text)+`,"multi_modal":[],"type":"text"}`)
}

func TestDocumentPoints(t *testing.T) {
	for _, tc := range []struct {
		name, kind, label, coords                string
		points                                   []GroundingPoint
		images                                   []DocumentImage
		wantCoords, extended, confidence, format string
		ordered                                  bool
	}{
		{"single", "points", "dot", testBlock + "1" + testPatch, []GroundingPoint{{1, 3, 6}}, []DocumentImage{testDocumentImage()}, `[{"mm_ix":0,"x":55,"y":32.5,"x_norm":0.6875,"y_norm":0.8125}]`, `<|PATCH_1|><|SUBPATCH_3|><|LOC_6|>1<|PATCH_32768|>`, "0.875", "null", false},
		{"multiple", "points", "dots", testBlock + "1" + testBlock + "2" + testPatch, []GroundingPoint{{1, 3, 6}, {1, 0, 0}}, []DocumentImage{testDocumentImage()}, `[{"mm_ix":0,"x":55,"y":32.5,"x_norm":0.6875,"y_norm":0.8125},{"mm_ix":0,"x":5,"y":2.5,"x_norm":0.0625,"y_norm":0.0625}]`, `<|PATCH_1|><|SUBPATCH_3|><|LOC_6|>1<|PATCH_1|><|SUBPATCH_0|><|LOC_0|>2<|PATCH_32768|>`, "null", "null", false},
		{"trace", "trace", "route", testBlock + "1" + testBlock + "2" + testPatch, []GroundingPoint{{1, 3, 6}, {1, 0, 0}}, []DocumentImage{testDocumentImage()}, `[{"mm_ix":0,"x":55,"y":32.5,"x_norm":0.6875,"y_norm":0.8125},{"mm_ix":0,"x":5,"y":2.5,"x_norm":0.0625,"y_norm":0.0625}]`, `<|PATCH_1|><|SUBPATCH_3|><|LOC_6|>1<|PATCH_1|><|SUBPATCH_0|><|LOC_0|>2<|PATCH_32768|>`, "null", `"trace"`, true},
		{"two_images", "points", "dots", testBlock + "1" + testBlock + "2" + testPatch, []GroundingPoint{{3, 3, 6}, {1, 0, 0}}, []DocumentImage{testDocumentImage(), testDocumentImage()}, `[{"mm_ix":1,"x":110,"y":65,"x_norm":0.6875,"y_norm":0.8125},{"mm_ix":0,"x":5,"y":2.5,"x_norm":0.0625,"y_norm":0.0625}]`, `<|PATCH_3|><|SUBPATCH_3|><|LOC_6|>1<|PATCH_1|><|SUBPATCH_0|><|LOC_0|>2<|PATCH_32768|>`, "null", "null", false},
		{"defaults", "points", "", testBlock + "1" + testPatch, []GroundingPoint{{1, 3, 6}}, []DocumentImage{testDocumentImage()}, `[{"mm_ix":0,"x":55,"y":32.5,"x_norm":0.6875,"y_norm":0.8125}]`, `<|PATCH_1|><|SUBPATCH_3|><|LOC_6|>1<|PATCH_32768|>`, "null", "null", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if len(tc.images) > 1 {
				tc.images[1].Width, tc.images[1].Height = 160, 80
			}
			raw := fmt.Sprintf(`<%s coords="%s">%s</%s>`, tc.kind, tc.coords, tc.label, tc.kind)
			extended := strings.Replace(raw, tc.coords, tc.extended, 1)
			labelJSON, _ := json.Marshal(tc.label)
			if tc.label == "" {
				raw = fmt.Sprintf(`<%s coords="%s"/>`, tc.kind, tc.coords)
				extended = strings.Replace(raw, tc.coords, tc.extended, 1)
				labelJSON = []byte("null")
			}
			grounding := &DocumentGrounding{Points: tc.points}
			if tc.confidence != "null" {
				p := 0.125
				grounding.NoPoint = &p
			}
			doc, err := DecodeDocument(raw, grounding, tc.images, DocumentDecodeOptions{})
			if err != nil {
				t.Fatal(err)
			}
			textJSON, _ := json.Marshal(`<points id="1">` + tc.label + `</points>`)
			extJSON, _ := json.Marshal(extended)
			assertDocumentJSON(t, doc, fmt.Sprintf(`{"text":%s,"type":"text","multi_modal":[{"coordinates":%s,"label":%s,"scale":null,"clip_points":false,"format_as":%s,"corresponding":"none","confidence":%s,"fov":null,"measurable":null,"ordered":%t,"type":"points","grounding_id":1,"text":%s}]}`, textJSON, tc.wantCoords, labelJSON, tc.format, tc.confidence, tc.ordered, extJSON))
		})
	}
}
