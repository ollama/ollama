package inkling2

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestLoopedExecutionPlan(t *testing.T) {
	config := textConfig{
		NumLayers:               24,
		ResidualBlockSize:       6,
		NormalizeResidualValues: true,
		Loop:                    &loopConfig{Start: 6, End: 18, Passes: 3, GateRank: 64},
	}
	for i := range config.NumLayers {
		if i%6 != 5 {
			config.LocalLayers = append(config.LocalLayers, i)
		}
	}
	plan, err := config.executionPlan()
	if err != nil {
		t.Fatal(err)
	}
	if len(plan) != 48 {
		t.Fatalf("decoder visits = %d, want 48", len(plan))
	}
	for _, span := range []struct{ firstVisit, firstLayer, length, pass int }{
		{0, 0, 18, 0},
		{18, 6, 12, 1},
		{30, 6, 12, 2},
		{42, 18, 6, 0},
	} {
		for offset := range span.length {
			index := span.firstVisit + offset
			layer := span.firstLayer + offset
			want := layerVisit{layer: layer, pass: span.pass, local: layer%6 != 5}
			if got := plan[index]; got != want {
				t.Errorf("decoder visit %d = %+v, want %+v", index, got, want)
			}
		}
	}
}

func TestExecutionPlanRejectsLoopInsideResidualBlock(t *testing.T) {
	config := textConfig{
		NumLayers:               24,
		ResidualBlockSize:       6,
		NormalizeResidualValues: true,
		Loop:                    &loopConfig{Start: 7, End: 18, Passes: 3, GateRank: 64},
	}
	if _, err := config.executionPlan(); err == nil {
		t.Fatal("expected an error for a loop starting inside a residual block")
	}
}

func TestExecutionPlanRejectsVariableLoop(t *testing.T) {
	cfg := textConfig{
		NumLayers: 4, ResidualBlockSize: 2, NormalizeResidualValues: true,
		Loop: &loopConfig{Start: 0, End: 2, Passes: 3, GateRank: 1, Variable: true},
	}
	if _, err := cfg.executionPlan(); err == nil {
		t.Fatal("accepted variable looping with a fixed execution plan")
	}
}

func TestExecutionPlanBoundsExpandedDepth(t *testing.T) {
	config := textConfig{
		NumLayers:               2,
		ResidualBlockSize:       1,
		NormalizeResidualValues: true,
		Loop:                    &loopConfig{Start: 0, End: 2, Passes: maxLayerCount / 2, GateRank: 1},
	}
	plan, err := config.executionPlan()
	if err != nil || len(plan) != maxLayerCount {
		t.Fatalf("plan at visit limit: %d visits, error %v", len(plan), err)
	}
	config.Loop.Passes++
	if _, err := config.executionPlan(); err == nil {
		t.Fatal("accepted a loop exceeding the visit limit")
	}
	config.Loop = nil
	config.NumLayers = maxLayerCount + 1
	if _, err := config.executionPlan(); err == nil {
		t.Fatal("accepted a decoder exceeding the layer limit")
	}
}

// Inkling 2 Small's published text_config: 48 layers, no loop, every sixth
// layer global.
const smallTextConfig = `{"model_max_length":1048576,"hidden_size":4608,"num_hidden_layers":48,"vocab_size":201024,"num_attention_heads":48,"num_key_value_heads":8,"head_dim":128,"d_rel":16,"rel_extent":1024,"q_bias":false,"o_bias":false,"log_scaling_n_floor":8192,"log_scaling_alpha":0.1,"rms_norm_eps":1e-06,"pre_norm_pre_affine":false,"final_norm_pre_affine":false,"use_value_norm_no_gamma":true,"qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,"local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22,24,25,26,27,28,30,31,32,33,34,36,37,38,39,40,42,43,44,45,46],"sconv_kernel_size":4,"unpadded_vocab_size":200058,"final_logit_softcapping":30.0,"swa_head_dim":128,"swa_num_attention_heads":48,"swa_num_key_value_heads":8,"sliding_window_size":1024,"n_layers_per_attn_res_block":6,"attn_res_normalize_values":true,"n_routed_experts":384,"num_experts_per_tok":8,"n_shared_experts":0,"intermediate_size":2304,"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"route_scale":8.0,"use_gate_bias":true}`

func TestSmallExecutionPlan(t *testing.T) {
	var config textConfig
	if err := json.Unmarshal([]byte(smallTextConfig), &config); err != nil {
		t.Fatal(err)
	}
	if err := config.validate(); err != nil {
		t.Fatal(err)
	}
	if err := config.checkArchitecture([]string{smallArchitecture}); err != nil {
		t.Fatal(err)
	}
	plan, err := config.executionPlan()
	if err != nil {
		t.Fatal(err)
	}
	if len(plan) != 48 {
		t.Fatalf("decoder visits = %d, want 48", len(plan))
	}
	for i, got := range plan {
		if want := (layerVisit{layer: i, local: i%6 != 5}); got != want {
			t.Errorf("decoder visit %d = %+v, want %+v", i, got, want)
		}
	}
}

func TestConfigRejectsPreAffineNorms(t *testing.T) {
	for _, field := range []string{"pre_norm_pre_affine", "final_norm_pre_affine"} {
		var config textConfig
		raw := strings.Replace(smallTextConfig, `"`+field+`":false`, `"`+field+`":true`, 1)
		if err := json.Unmarshal([]byte(raw), &config); err != nil {
			t.Fatal(err)
		}
		if err := config.validate(); err == nil || !strings.Contains(err.Error(), "pre-affine") {
			t.Errorf("%s: validate() = %v, want a pre-affine error", field, err)
		}
	}
}

func TestConfigMatchesArchitecture(t *testing.T) {
	looped := textConfig{Loop: &loopConfig{}}
	for _, tc := range []struct {
		name   string
		config textConfig
		arch   string
		ok     bool
	}{
		{"Mini with loop", looped, loopArchitecture, true},
		{"Mini without loop", textConfig{}, loopArchitecture, false},
		{"Small without loop", textConfig{}, smallArchitecture, true},
		{"Small with loop", looped, smallArchitecture, false},
	} {
		if err := tc.config.checkArchitecture([]string{tc.arch}); (err == nil) != tc.ok {
			t.Errorf("%s: checkArchitecture() = %v", tc.name, err)
		}
	}
}
