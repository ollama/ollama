package qwen4_exp

// openFileCeiling is the hard limit itself: Linux accepts any soft open-file
// limit up to it.
func openFileCeiling(hard uint64) uint64 { return hard }
