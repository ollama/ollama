package mlxrunner

import (
	"slices"

	"github.com/ollama/ollama/mlxrunner/cache"
)

// maxBranchCheckpointBytes caps the recurrent state retained by one marker
// in each prefix cache.
const maxBranchCheckpointBytes int64 = 160 << 20

// Test caches stand in for native layers and snapshot backing.
var (
	checkpointLayerKind = func(c cache.Cache) (attentionKV, recurrent, rotating bool) {
		_, attentionKV = c.(*cache.KVCache)
		_, rotating = c.(*cache.RotatingKVCache)
		return attentionKV, cache.IsRecurrent(c), rotating
	}
	checkpointCopyFreeMerge = cache.CanMergeWithoutCopy
	checkpointSharesBacking = cache.SharesBacking
)

func (c *prefixCache) supportsBranchCheckpoints() bool {
	hasKV, hasRecurrent := false, false
	for _, layer := range c.caches {
		if layer == nil {
			continue
		}
		attentionKV, recurrent, rotating := checkpointLayerKind(layer)
		if rotating {
			return false
		}
		hasKV = hasKV || attentionKV
		hasRecurrent = hasRecurrent || recurrent
	}
	return hasKV && hasRecurrent
}

func (c *prefixCache) canProtectCheckpoint(node *trieNode) bool {
	return !node.user && c.hasCheckpointState(node)
}

// hasCheckpointState requires independently owned snapshots for every
// recurrent layer and complete sliceable history from the root.
func (c *prefixCache) hasCheckpointState(node *trieNode) bool {
	if !c.supportsBranchCheckpoints() {
		return false
	}
	var bytes int64
	for i, layer := range c.caches {
		if layer == nil {
			continue
		}
		if _, recurrent, _ := checkpointLayerKind(layer); recurrent {
			if i >= len(node.snapshots) || node.snapshots[i] == nil || checkpointSharesBacking(node.snapshots[i]) {
				return false
			}
			bytes += int64(node.snapshots[i].Size())
		} else {
			for n := node; n.parent != nil; n = n.parent {
				if i >= len(n.snapshots) || n.snapshots[i] == nil {
					return false
				}
			}
		}
	}
	return bytes <= maxBranchCheckpointBytes
}

// supportsPeriodicCheckpoints requires both attention and recurrent state
// with sliceable history for any companion layers.
func (c *prefixCache) supportsPeriodicCheckpoints() bool {
	hasKV, hasRecurrent := false, false
	for _, layer := range c.caches {
		switch layer.(type) {
		case *cache.KVCache:
			hasKV = true
		case *cache.RecurrentCache:
			hasRecurrent = true
		case nil, *cache.HiddenCache:
		default:
			return false
		}
	}
	return hasKV && hasRecurrent
}

// checkpointMergeWithoutCopy checks the merge of a unary node with its child.
func (c *prefixCache) checkpointMergeWithoutCopy(node *trieNode) bool {
	child := node.children[0]
	for i, layer := range c.caches {
		var parentSnap, childSnap cache.Snapshot
		if i < len(node.snapshots) {
			parentSnap = node.snapshots[i]
		}
		if i < len(child.snapshots) {
			childSnap = child.snapshots[i]
		}
		if !checkpointCopyFreeMerge(layer, parentSnap, childSnap) {
			return false
		}
	}
	return true
}

// protectCheckpoint moves the cache's single marker to a completed branch
// capture. A unary predecessor that compaction would otherwise have retired
// can merge without a copy or yield its recurrent state while keeping its KV.
func (c *prefixCache) protectCheckpoint(node *trieNode) {
	if node == nil || node == c.root {
		return
	}
	if node.protected {
		// Revalidating the current marker intentionally does not re-arm the guard.
		c.revalidateCheckpoint(node)
		return
	}
	if !c.canProtectCheckpoint(node) {
		return
	}

	var previous *trieNode
	walkNodes(c.root, func(n *trieNode) bool {
		if n.protected {
			previous = n
			return false
		}
		return true
	})

	mergePrevious := false
	if previous != nil {
		if previous.parent != nil && !previous.user && len(previous.children) == 1 {
			if len(c.activePath) == 0 || previous == c.activePath[len(c.activePath)-1] {
				return
			}
			mergePrevious = c.checkpointMergeWithoutCopy(previous)
			if !mergePrevious {
				c.shedCheckpoint(previous)
			}
		}
		previous.protected = false
	}
	node.protected = true
	c.guardCheckpointUntilLookup = true
	if mergePrevious {
		// If node is the child being merged, its marker moves to the survivor.
		c.evictNode(previous)
	}
}

// guardsCheckpoint reports whether node is the armed marker inside the active
// path or at its frontier below the live cache offset. A completed branch capture
// arms the guard when it becomes the marker. The next admitted lookup consumes it
// when this cache is the destination or a peer, and closing the cache clears it.
// The static snapshot limit, memory-observation failure fallback, and free-page
// shortfall override the guard.
func (c *prefixCache) guardsCheckpoint(node *trieNode) bool {
	if !node.protected || !c.guardCheckpointUntilLookup {
		return false
	}
	i := slices.Index(c.activePath, node)
	return i >= 0 && c.checkpointOnLivePath(i)
}

// guardsPeriodicCheckpoint keeps the first scheduled periodic boundary and
// the deepest eligible periodic boundary on the live path.
func (c *prefixCache) guardsPeriodicCheckpoint(node *trieNode) bool {
	if node.periodic == periodicCaptureNone {
		return false
	}
	i := slices.Index(c.activePath, node)
	if i < 0 || !c.checkpointOnLivePath(i) || !c.hasCheckpointState(node) {
		return false
	}
	if node.periodic == periodicCaptureFirst && i == slices.IndexFunc(c.activePath, func(n *trieNode) bool {
		return n.periodic == periodicCaptureFirst
	}) {
		return true
	}
	for j := len(c.activePath) - 1; j > i; j-- {
		deeper := c.activePath[j]
		if deeper.periodic != periodicCaptureNone && c.checkpointOnLivePath(j) && c.hasCheckpointState(deeper) {
			return false
		}
	}
	return true
}

func (c *prefixCache) checkpointOnLivePath(i int) bool {
	// An idle trim can remove the newer leaves without rewinding the live
	// caches. A checkpoint below the live offset still needs its row.
	return i < len(c.activePath)-1 || c.activePath[i].endOffset < c.minCacheOffset()
}

func (c *prefixCache) revalidateCheckpoint(node *trieNode) {
	if node.protected && !c.canProtectCheckpoint(node) {
		node.protected = false
	}
}

// shedCheckpoint drops the recurrent state and marker while retaining the
// edge's KV snapshots and their materialization accounting.
func (c *prefixCache) shedCheckpoint(node *trieNode) {
	kept := slices.Clone(node.snapshots)
	for i, layer := range c.caches {
		if i >= len(kept) || kept[i] == nil {
			continue
		}
		if _, recurrent, _ := checkpointLayerKind(layer); recurrent {
			kept[i] = nil
		}
	}
	for i, old := range node.swapSnapshots(kept, &c.pagedOutBytes) {
		if old != nil && kept[i] == nil {
			old.Close()
		}
	}
	node.protected = false
}

func checkpointRank(node *trieNode) int {
	if node.protected {
		return 1
	}
	return 0
}

// staticEvictionRank prefers ordinary victims, then protected checkpoints.
// In checkpoint-capable caches, copy-requiring merges go last.
func (c *prefixCache) staticEvictionRank(node *trieNode) int {
	if !node.protected && len(node.children) == 1 && c.supportsBranchCheckpoints() && !c.checkpointMergeWithoutCopy(node) {
		return 2
	}
	return checkpointRank(node)
}
