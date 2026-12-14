//go:build !linux

package cmd

import "github.com/spf13/cobra"

func newTrayCmd() *cobra.Command { return nil }
