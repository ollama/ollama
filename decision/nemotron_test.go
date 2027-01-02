package decision

import (
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

func TestNemotronDecision(t *testing.T) {
	var req Request
	if err := json.Unmarshal([]byte(`{"model":"m","state":{"z":2,"a":1},"questions":{
  "pick":{"type":"choice","instructions":{"pick":true},"criteria":{"z":null,"a":{"desc":"A"}}},
  "yes":{"type":"noul","instructions":"Is it?"},
  "rate":{"type":"score","instructions":"Rate","criteria":[0,{"nested":1},null]}
 }}`), &req); err != nil {
		t.Fatal(err)
	}
	c, err := Compile(req, "nemotron-decision")
	if err != nil {
		t.Fatal(err)
	}
	n := c.Request.Native
	if n == nil || string(n.State) != `{"z":2,"a":1}` || len(n.Questions) != 3 ||
		n.Questions[0].Name != "pick" || n.Questions[1].Name != "yes" || n.Questions[2].Name != "rate" {
		t.Fatalf("native request: %+v", n)
	}
	l := float32(math.Log(3))
	a, err := c.Answer("m", llm.ScoreResponse{Logits: [][]float32{{l, 0}, {0, l}, {0, l, 0}}})
	if err != nil {
		t.Fatal(err)
	}
	pick, _ := a.Answers.Get("pick")
	yes, _ := a.Answers.Get("yes")
	rate, _ := a.Answers.Get("rate")
	p, r := pick.(ChoiceAnswer), rate.(ScoreAnswer)
	legend, _ := json.Marshal(r.Legend)
	if p.Choice != "z" || math.Abs(p.Confidence-0.5) > 1e-6 ||
		math.Abs(yes.(NoulAnswer).Noul-0.75) > 1e-6 || math.Abs(r.Score-1) > 1e-6 ||
		math.Abs(r.Confidence-0.4) > 1e-6 || string(legend) != `{"0":0,"1":{"nested":1},"2":null}` {
		t.Fatalf("wrong answers: %+v %+v %+v %s", p, yes, r, legend)
	}
}

func TestNemotronLimits(t *testing.T) {
	for _, tc := range []struct {
		kind, criteria string
		valid          bool
	}{
		{"score", `[` + strings.Repeat("0,", 255) + `0]`, true},
		{"score", `[` + strings.Repeat("0,", 256) + `0]`, false},
		{"choice", `{"x":1}`, false},
		{"choice", `{"":0,"x":1}`, false},
		{"noul", `{"yes":true}`, false},
		{"noul", `{"false":null}`, true},
	} {
		q := Question{Type: tc.kind, Instructions: json.RawMessage(`"q"`), Criteria: json.RawMessage(tc.criteria)}
		if _, err := NemotronChoices(q); (err == nil) != tc.valid {
			t.Errorf("%s %d bytes: %v", tc.kind, len(tc.criteria), err)
		}
	}
	good := Question{Type: "noul", Instructions: json.RawMessage(`"q"`)}
	for _, test := range []struct {
		name  string
		q     Question
		img   bool
		count int
	}{{"", good, false, 1}, {"missing", Question{Type: "noul"}, false, 1}, {"img", good, true, 1}, {"empty", good, false, 0}, {"many", good, false, 65}} {
		r := Request{Model: "test", State: json.RawMessage(`null`), Questions: &Questions{}}
		for i := range test.count {
			r.Questions.Set(test.name+strings.Repeat("a", i), test.q)
		}
		if test.img {
			r.Images = []api.ImageData{{1}}
		}
		if _, err := Compile(r, "nemotron-decision"); err == nil {
			t.Errorf("accepted %q", test.name)
		}
	}
}
