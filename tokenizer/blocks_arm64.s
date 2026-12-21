//go:build !purego

#include "go_asm.h"
#include "textflag.h"

// Compare 64 class bytes to one class. Weight matching lanes by their
// bit positions, then reduce groups of eight into a single mask byte.
#define MASK(class) \
	VCMEQ	class, V4.B16, V8.B16 ; \
	VCMEQ	class, V5.B16, V9.B16 ; \
	VCMEQ	class, V6.B16, V10.B16 ; \
	VCMEQ	class, V7.B16, V11.B16 ; \
	VAND	V25.B16, V8.B16, V8.B16 ; \
	VAND	V25.B16, V9.B16, V9.B16 ; \
	VAND	V25.B16, V10.B16, V10.B16 ; \
	VAND	V25.B16, V11.B16, V11.B16 ; \
	VADDP	V9.B16, V8.B16, V8.B16 ; \
	VADDP	V11.B16, V10.B16, V10.B16 ; \
	VADDP	V10.B16, V8.B16, V8.B16 ; \
	VADDP	V8.B16, V8.B16, V8.B16 ; \
	VST1.P	V8.D[0], 8(R3)

// func classify(s string, table *[128]byte, dst *[8]wordMasks)
TEXT ·classify(SB), NOSPLIT, $0-32
	MOVD	s_base+0(FP), R0
	MOVD	s_len+8(FP), R1
	MOVD	table+16(FP), R2
	MOVD	dst+24(FP), R3
	VLD1.P	64(R2), [V16.B16, V17.B16, V18.B16, V19.B16]
	VLD1	(R2), [V20.B16, V21.B16, V22.B16, V23.B16]
	VMOVI	$64, V24.B16
	MOVD	$0x8040201008040201, R4
	VMOV	R4, V25.D[0]
	VMOV	R4, V25.D[1]
	VMOVI	$1, V26.B16
	VMOVI	$2, V27.B16
	VMOVI	$3, V28.B16
	VMOVI	$4, V29.B16
	VMOVI	$5, V30.B16
	VMOVI	$6, V31.B16
	VMOVI	$7, V14.B16
	VMOVI	$8, V15.B16

loop:
	// Look up bytes 0..63, then 64..127. VTBL returns zero out of
	// range. VTBX preserves the previous result for out-of-range bytes.
	VLD1	(R0), [V0.B16, V1.B16, V2.B16, V3.B16]
	VTBL	V0.B16, [V16.B16, V17.B16, V18.B16, V19.B16], V4.B16
	VTBL	V1.B16, [V16.B16, V17.B16, V18.B16, V19.B16], V5.B16
	VTBL	V2.B16, [V16.B16, V17.B16, V18.B16, V19.B16], V6.B16
	VTBL	V3.B16, [V16.B16, V17.B16, V18.B16, V19.B16], V7.B16
	VSUB	V24.B16, V0.B16, V0.B16
	VSUB	V24.B16, V1.B16, V1.B16
	VSUB	V24.B16, V2.B16, V2.B16
	VSUB	V24.B16, V3.B16, V3.B16
	VTBX	V0.B16, [V20.B16, V21.B16, V22.B16, V23.B16], V4.B16
	VTBX	V1.B16, [V20.B16, V21.B16, V22.B16, V23.B16], V5.B16
	VTBX	V2.B16, [V20.B16, V21.B16, V22.B16, V23.B16], V6.B16
	VTBX	V3.B16, [V20.B16, V21.B16, V22.B16, V23.B16], V7.B16

	// Store in wordMasks field order.
	MASK(V26.B16)
	MASK(V27.B16)
	MASK(V28.B16)
	MASK(V29.B16)
	MASK(V30.B16)
	MASK(V31.B16)
	MASK(V14.B16)
	MASK(V15.B16)
	ADD	$const_wordStride, R0
	SUB	$const_wordStride, R1
	CMP	$64, R1
	BGE	loop
	RET
