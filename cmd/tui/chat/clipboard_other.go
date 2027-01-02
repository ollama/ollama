//go:build !windows

package chat

import (
	"context"
	"errors"
)

func writeWindowsClipboard(context.Context, string) error { return errors.ErrUnsupported }
