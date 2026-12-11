package qwen3_5

// NVFP4 codes decode through binary16: a code's exponent and mantissa bits
// sit in a binary16 number's low exponent bits and top mantissa bit, at a
// bias that sends the exponent-0 codes into the subnormals. Scaling by 2^14
// (E2M1) or 2^8 (E4M3) restores the code's value exactly.
const nvfp4DecodeMetal = `
// A tensor's global scale is stored over the NVFP4 max product,
// mlx.Nvfp4MaxProduct (6 * 448).
constant float nvfp4_global_unit = 1.0f / 2688.0f;

// The codes at bits 4k and 4k + 16 of a word, as one half2.
inline half2 e2m1_codes(uint word) {
    return as_type<half2>(((word << 12) & 0x80008000u) | ((word << 9) & 0x0E000E00u)) * 16384.0h;
}

// e4m3 decodes an E4M3 block scale: the sign moves to binary16's sign bit,
// and the NaN code (all seven low bits set) carries into binary16's top
// exponent bit, so it stays NaN.
inline float e4m3(uchar bits) {
    ushort b = bits;
    ushort nan = ((b & 0x7f) + 1) & 0x80;
    return float(as_type<half>(ushort(((b & 0x80) << 8) | ((b & 0x7f) << 7) | (nan << 7)))) * 256.0f;
}

inline float bf16_low(uint pair) {
    return as_type<float>(pair << 16);
}

inline float bf16_high(uint pair) {
    return as_type<float>(pair & 0xffff0000u);
}

// The activation values of a code word's low and high nibbles against the
// word, in single precision.
inline float dot8(float4 low, float4 high, uint word) {
    float2 p0 = float2(e2m1_codes(word)), p1 = float2(e2m1_codes(word >> 4));
    float2 p2 = float2(e2m1_codes(word >> 8)), p3 = float2(e2m1_codes(word >> 12));
    return dot(low, float4(p0.x, p1.x, p2.x, p3.x)) + dot(high, float4(p0.y, p1.y, p2.y, p3.y));
}
`
