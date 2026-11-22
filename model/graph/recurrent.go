package graph

import (
	"fmt"
	"slices"
)

// Recurrent declares numerical leaves for whole, captured, and split segments.
type Recurrent struct {
	Cache   string          `json:"cache"`
	Short   []Function      `json:"short"`
	Capture []Function      `json:"capture"`
	Prepare Function        `json:"prepare"`
	Row     Function        `json:"row"`
	Long    []RecurrentCase `json:"long"`
}

type RecurrentCase struct {
	Min    int      `json:"min"`
	Max    int      `json:"max"`
	Call   Function `json:"call"`
	Length bool     `json:"length"`
}

func (r Recurrent) functions() []Function {
	functions := append(slices.Clone(r.Short), r.Capture...)
	functions = append(functions, r.Prepare, r.Row)
	for _, c := range r.Long {
		functions = append(functions, c.Call)
	}
	return functions
}

func (r Recurrent) validate(context int) error {
	if len(r.Short) < 1 || len(r.Short) > context || len(r.Capture) != len(r.Short) {
		return fmt.Errorf("invalid recurrent short/capture bank length")
	}
	check := func(f Function, inputs, outputs int) error {
		if err := f.validate(inputs); err != nil {
			return err
		}
		if f.OutputCount != outputs {
			return fmt.Errorf("recurrent function %s requires %d outputs", f.File, outputs)
		}
		return nil
	}
	for i, f := range r.Short {
		if err := check(f, 5, 2); err != nil {
			return fmt.Errorf("recurrent short %d: %w", i+1, err)
		}
		if err := check(r.Capture[i], 5, i+2); err != nil {
			return fmt.Errorf("recurrent capture %d: %w", i+1, err)
		}
	}
	if r.Capture[0] != r.Short[0] {
		return fmt.Errorf("recurrent capture Q1 must reuse short Q1")
	}
	if err := check(r.Prepare, 5, 5); err != nil {
		return fmt.Errorf("recurrent prepare: %w", err)
	}
	if err := check(r.Row, 6, 2); err != nil {
		return fmt.Errorf("recurrent row: %w", err)
	}
	cases := slices.Clone(r.Long)
	slices.SortFunc(cases, func(a, b RecurrentCase) int {
		if a.Min < b.Min {
			return -1
		}
		if a.Min > b.Min {
			return 1
		}
		return 0
	})
	next := len(r.Short) + 1
	for _, c := range cases {
		if c.Min < len(r.Short)+1 || c.Min > c.Max || c.Max > context {
			return fmt.Errorf("invalid recurrent long interval")
		}
		if c.Min != next {
			return fmt.Errorf("recurrent long coverage gap/overlap")
		}
		inputs := 6
		if c.Length {
			inputs++
		}
		if err := check(c.Call, inputs, 2); err != nil {
			return fmt.Errorf("recurrent long: %w", err)
		}
		next = c.Max + 1
	}
	if next != context+1 {
		return fmt.Errorf("incomplete recurrent long coverage")
	}
	return nil
}
