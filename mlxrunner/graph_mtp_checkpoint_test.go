package mlxrunner

import (
	"fmt"
	"reflect"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/qwen3_5"
)

func TestGraphMTPCheckpoint(t *testing.T) {
	fixtures := graphCheckpointFixtures(t, "OLLAMA_GRAPH_MTP_MODEL", "OLLAMA_GRAPH_MTP_REFERENCE")
	candidateRoot, referenceRoot := graphCheckpointOpen(t, fixtures[0]), graphCheckpointOpen(t, fixtures[1])
	d := graphCheckpointDescriptor(t, candidateRoot, 5)
	if d.Draft == nil || d.Draft.Method != "mtp" {
		t.Fatal("candidate must declare inline MTP")
	}
	if _, present := referenceRoot.Manifest.ConfigLayer("graph.json"); present {
		t.Fatal("reference must use the original native forward")
	}
	if !reflect.DeepEqual(candidateRoot.Manifest.TensorLayers(), referenceRoot.Manifest.TensorLayers()) {
		t.Fatal("candidate changed the original physical tensor descriptors")
	}
	graphCheckpointRequireNative(t)
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			candidate := graphCheckpointLoad(t, candidateRoot)
			defer graphCheckpointClose(candidate)
			reference := graphCheckpointLoad(t, referenceRoot)
			defer graphCheckpointClose(reference)
			if _, ok := reference.Model.(*qwen3_5.Model); !ok {
				t.Fatalf("reference has wrong constructor %T", reference.Model)
			}
			getDraft := func(m model.Model) model.DraftModel {
				sd, ok := m.(model.SelfDraft)
				if !ok || sd.SelfDraft() == nil {
					t.Fatalf("missing inline draft on %T", m)
				}
				return sd.SelfDraft()
			}
			cd, rd := getDraft(candidate.Model), getDraft(reference.Model)
			cc, rc := candidate.cache.caches, reference.cache.caches
			cdc, rdc := cd.NewCaches(), rd.NewCaches()
			for _, owners := range [][]cache.Cache{cdc, rdc} {
				for _, c := range owners {
					defer c.Free()
				}
			}
			graphCheckpointIndependent(t, cc, rc)
			graphCheckpointIndependent(t, cdc, rdc)
			if newSpeculation(candidate, pipelineSlot, cd, cc, cdc).drafter.draftLimit() != 0 {
				t.Fatal("inline graph MTP imposed a draft-depth cap")
			}
			position, comparisons := 0, 0
			var candidateCuts, referenceCuts [][]cache.Snapshot
			defer func() {
				for _, sets := range [][][]cache.Snapshot{candidateCuts, referenceCuts} {
					for _, cuts := range sets {
						for _, cut := range cuts {
							if cut != nil {
								cut.Close()
							}
						}
					}
				}
			}()
			for _, query := range []int{16, 3, 12} {
				capture := query != 16
				if capture {
					scheduleSpeculation(cc, position+1, query-1)
					scheduleSpeculation(rc, position+1, query-1)
				}
				mlx.Scoped(func() {
					b := graphCheckpointBatch(position, graphCheckpointTokens(position, query))
					want, wa := reference.Model.Forward(b, cache.Layers(rc))
					got, ga := candidate.Model.Forward(b, cache.Layers(cc))
					name := fmt.Sprintf("query=%d position=%d", query, position)
					assertPreparedArrayEqual(t, name+" target hidden", want, got)
					assertPreparedArrayEqual(t, name+" target conditioning", wa, ga)
					assertPreparedArrayEqual(t, name+" whole-block head", reference.Model.Unembed(want), candidate.Model.Unembed(got))
					comparisons += 3
					db := graphCheckpointBatch(position, graphCheckpointTokens(position+1, query))
					db.Hidden = wa
					wd, wda := rd.Forward(db, cache.Layers(rc), cache.Layers(rdc))
					db.Hidden = ga
					gd, gda := cd.Forward(db, cache.Layers(cc), cache.Layers(cdc))
					assertPreparedArrayEqual(t, name+" draft hidden", wd, gd)
					assertPreparedArrayEqual(t, name+" draft conditioning", wda, gda)
					assertPreparedArrayEqual(t, name+" draft head", rd.Unembed(wd), cd.Unembed(gd))
					comparisons += 3
				})
				position += query
				if capture {
					for _, side := range []struct {
						owners []cache.Cache
						keep   *[][]cache.Snapshot
					}{{cc, &candidateCuts}, {rc, &referenceCuts}} {
						for _, owner := range side.owners {
							cuts := owner.TakeSnapshots()
							if len(cuts) != query-1 {
								t.Fatal("missing per-token snapshot schedule")
							}
							if query == 12 {
								*side.keep = append(*side.keep, cuts)
							} else {
								for _, cut := range cuts {
									if cut == nil {
										t.Fatal("missing interior snapshot")
									}
									cut.Close()
								}
							}
						}
					}
				}
				comparisons += graphCheckpointCompareOwners(t, "target", rc, cc, position)
				comparisons += graphCheckpointCompareOwners(t, "draft", rdc, cdc, position)
				t.Logf("matched native target/draft/head/cache outputs at query=%d position=%d", query, position)
			}
			cutPosition := position - 12 + 2
			for i := range cc {
				if candidateCuts[i][1] == nil || referenceCuts[i][1] == nil || !cc[i].Restore(candidateCuts[i][1], cutPosition) || !rc[i].Restore(referenceCuts[i][1], cutPosition) {
					t.Fatal("interior restore failed")
				}
			}
			comparisons += graphCheckpointCompareOwners(t, "restored target", rc, cc, cutPosition)
			mlx.Scoped(func() {
				b := graphCheckpointBatch(cutPosition, []int32{71})
				want, _ := reference.Model.Forward(b, cache.Layers(rc))
				got, _ := candidate.Model.Forward(b, cache.Layers(cc))
				comparisons += graphCheckpointOutputs(t, "divergent continuation", reference.Model, candidate.Model, want, got)
			})
			comparisons += graphCheckpointCompareOwners(t, "continued target", rc, cc, cutPosition+1)
			t.Logf("complete exact array comparisons=%d; independent native weights, target/draft caches, per-token restore and divergent continuation", comparisons)
		})
	})
}
