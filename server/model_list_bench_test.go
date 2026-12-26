package server

import (
	"context"
	"fmt"
	"net/http/httptest"
	"slices"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

// Benchmarks needing t-based fixtures (createBinFile takes *testing.T) are
// driven through testing.Benchmark from inside a Test. Run with -run, e.g.
//
//	go test ./server -run TestBenchModelCatalog -v -count 1
func benchSix(t *testing.T, label string, f func(b *testing.B)) {
	t.Helper()
	var ns []float64
	var last testing.BenchmarkResult
	for i := 0; i < 6; i++ {
		last = testing.Benchmark(func(b *testing.B) {
			b.ReportAllocs()
			f(b)
		})
		ns = append(ns, float64(last.NsPerOp()))
	}
	slices.Sort(ns)
	med := (ns[2] + ns[3]) / 2
	t.Logf("RESULT %-34s median %12.0f ns/op (min %.0f max %.0f)  %d B/op  %d allocs/op", label, med, ns[0], ns[5], last.AllocedBytesPerOp(), last.AllocsPerOp())
}

func TestBenchModelCatalog(t *testing.T) {
	gin.SetMode(gin.TestMode)
	for _, n := range []int{20, 100} {
		t.Run(fmt.Sprintf("N=%d", n), func(t *testing.T) {
			setTestHome(t, t.TempDir())
			start := time.Now()
			for i := 0; i < n; i++ {
				createListedModelFromKV(t, fmt.Sprintf("bench-model-%d", i), map[string]any{
					"test.context_length":   uint32(4096),
					"test.embedding_length": uint32(384),
				}, fmt.Sprintf("{{ .prompt }}{{ if .tools }}{{ .tools }}{{ end }}{{ if .suffix }}{{ .suffix }}{{ end }} %d", i))
			}
			t.Logf("created %d models in %s", n, time.Since(start))

			// warm (first call extracts sidecars)
			ms, err := listModels(context.Background())
			if err != nil || len(ms) != n {
				t.Fatalf("listModels err=%v len=%d", err, len(ms))
			}

			target := fmt.Sprintf("bench-model-%d", n/2)
			targetName := model.ParseName(target)

			benchSix(t, fmt.Sprintf("C-2 listModels N=%d", n), func(b *testing.B) {
				for b.Loop() {
					if _, err := listModels(context.Background()); err != nil {
						b.Fatal(err)
					}
				}
			})
			benchSix(t, fmt.Sprintf("C-2 ListHandler N=%d", n), func(b *testing.B) {
				var s Server
				for b.Loop() {
					w := httptest.NewRecorder()
					c, _ := gin.CreateTestContext(w)
					c.Request = httptest.NewRequest("GET", "/api/tags", nil)
					s.ListHandler(c)
					if w.Code != 200 {
						b.Fatal(w.Code)
					}
				}
			})
			benchSix(t, fmt.Sprintf("C-1 lookupThinking N=%d", n), func(b *testing.B) {
				for b.Loop() {
					lookupThinking(target)
				}
			})
			benchSix(t, fmt.Sprintf("C-3 manifest.FindName N=%d", n), func(b *testing.B) {
				for b.Loop() {
					if _, err := manifest.FindName(targetName); err != nil {
						b.Fatal(err)
					}
				}
			})
			benchSix(t, fmt.Sprintf("C-3 getExistingName N=%d", n), func(b *testing.B) {
				for b.Loop() {
					if _, err := getExistingName(targetName); err != nil {
						b.Fatal(err)
					}
				}
			})
			// context: pieces of lookupThinking
			benchSix(t, fmt.Sprintf("ctx GetModel N=%d", n), func(b *testing.B) {
				for b.Loop() {
					if _, err := GetModel(target); err != nil {
						b.Fatal(err)
					}
				}
			})
		})
	}
}
