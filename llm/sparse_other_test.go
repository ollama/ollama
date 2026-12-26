//go:build !windows

package llm

import "os"

func markModelFileSparse(*os.File) {}
