//go:build cgo && (darwin || (linux && cuda))

package main

import (
	"context"
	"errors"
	"slices"
	"testing"
)

func job(ids []int32, n int) *request {
	return &request{ctx: context.Background(), ids: ids, maxNew: n, out: make(chan result, 32)}
}

func TestPrefix(t *testing.T) {
	slots := []slot{{cached: []int32{1, 2, 3}}, {cached: []int32{1, 2, 4, 5}}}
	a := job([]int32{1, 2, 4, 5}, 1)
	assign(slots, a)
	if a.reused != 3 || slots[1].request != a {
		t.Fatal("last prompt token must be evaluated again")
	}
	b := job([]int32{1, 2, 4, 9}, 1)
	assign(slots, b)
	if b.reused != 2 || slots[0].request != b {
		t.Fatal("reused an active slot")
	}

	// Repeated small rewinds must not walk past the oldest retained state.
	s := slot{cached: make([]int32, rewind+100), floor: 100}
	if s.prefix(make([]int32, 101)) != 100 {
		t.Fatal("oldest valid prefix was dropped")
	}
	s.cached = s.cached[:110]
	if s.prefix(make([]int32, 100)) != 0 {
		t.Fatal("reused expired convolution state")
	}
}

func TestMixedBatch(t *testing.T) {
	short := job([]int32{9}, 2)
	long := job(make([]int32, batch+1), 1)
	q := make(chan *request, 2)
	q <- short
	q <- long
	close(q)
	calls := 0
	schedule(q, 2, func(rows []token, n int) ([]int32, error) {
		calls++
		if len(rows) > batch || n != 1 {
			t.Fatalf("got %d rows, %d outputs", len(rows), n)
		}
		last := rows[len(rows)-1]
		if calls == 1 && (last.slot != 0 || last.id != 9 || len(rows) != batch/2+1) {
			t.Fatal("short prompt lost its output")
		}
		if calls == 2 && (last.slot != 0 || last.id != 10 || last.pos != 1) {
			t.Fatal("decode blocked by prefill")
		}
		if calls == 3 && (last.slot != 1 || last.pos != batch) {
			t.Fatal("long prompt position")
		}
		return []int32{int32(last.id) + 1}, nil
	}, func(int32) bool { return false })
	if calls != 3 || (<-short.out).id != 10 || (<-short.out).reason != "length" || (<-long.out).id != 1 {
		t.Fatal("mixed output")
	}
}

func TestRejectDraft(t *testing.T) {
	req := job([]int32{1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3}, 10)
	q := make(chan *request, 1)
	q <- req
	close(q)
	var calls int
	schedule(q, 1, func(rows []token, n int) ([]int32, error) {
		calls++
		switch calls {
		case 1:
			return []int32{4}, nil
		case 2:
			if n < 4 || rows[1].id != 5 || rows[2].id != 6 {
				t.Fatal("missing draft")
			}
			ids := make([]int32, n)
			ids[0], ids[1] = 5, 9
			return ids, nil
		default:
			if n != 1 || rows[0].pos != 13 || rows[0].id != 9 {
				t.Fatal("unverified suffix committed")
			}
			return []int32{0}, nil
		}
	}, func(id int32) bool { return id == 0 })
	if calls != 3 || req.generated != 4 || !slices.Equal(req.ids[11:], []int32{4, 5, 9}) {
		t.Fatal("draft acceptance", req.ids)
	}
}

func TestCancelAndFail(t *testing.T) {
	q := make(chan *request, 2)
	a, b := job([]int32{4}, 1), job([]int32{5}, 1)
	ctx, cancel := context.WithCancel(a.ctx)
	a.ctx = ctx
	cancel()
	q <- a
	q <- b
	close(q)
	fault := errors.New("device failed")
	schedule(q, 2, func(rows []token, n int) ([]int32, error) {
		if n != 1 || rows[0].id != 5 {
			t.Fatal("evaluating cancelled request")
		}
		return nil, fault
	}, nil)
	if len(a.out) != 0 || (<-b.out).err != fault {
		t.Fatal("device error not reported")
	}
}
