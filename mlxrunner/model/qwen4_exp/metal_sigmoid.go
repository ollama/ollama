package qwen4_exp

// mlxSigmoidMetal is MLX's Sigmoid op on T: the input and every step round to
// T as the op's arithmetic does, so a kernel's sigmoid matches the graph's bit
// for bit. The mirrored form keeps the negative side exact.
const mlxSigmoidMetal = `
template <typename T>
inline T mlx_sigmoid(float x) {
    float v = float(T(x));
    T y = T(1.0f / float(T(1.0f + float(T(metal::precise::exp(metal::abs(v)))))));
    return v < 0.0f ? y : T(1.0f - float(y));
}
`
