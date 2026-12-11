package qwen4_exp

// mlxSigmoidMetal is MLX's Sigmoid formula computed in fp32 and rounded once
// to T, where MLX's BF16 op rounds each step; the mirrored form keeps the
// negative side exact.
const mlxSigmoidMetal = `
template <typename T>
inline T mlx_sigmoid(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return T((x < 0.0f) ? y : 1.0f - y);
}
`
