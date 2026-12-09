//go:build !((darwin || linux || windows) && (amd64 || arm64))

package agentbundle

import "embed"

var bin embed.FS
