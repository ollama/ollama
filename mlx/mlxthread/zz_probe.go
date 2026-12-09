package mlxthread

import "os"

// Local probe (not for upstream).
var probeNoQoS = os.Getenv("INK_NOQOS") != ""
