package qwen4_exp

// mlxSigmoidMetal is MLX's Sigmoid kernel for bf16: the exp runs in fp32, and
// the mirrored form keeps the negative side exact.
const mlxSigmoidMetal = `
template <typename T>
inline T mlx_sigmoid(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return T((x < 0.0f) ? y : 1.0f - y);
}
`
