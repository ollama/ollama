package main

import "testing"

func TestImportRangeSymbolIsOptional(t *testing.T) {
	if !optionalSymbols["mlx_imported_function_new_range"] {
		t.Fatal("range import must not prevent older payloads from loading loose graphs")
	}
}
