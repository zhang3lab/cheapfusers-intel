// torch_rng.cpp -- PyTorch CPU randn reproduction (see torch_rng.h).
#include "torch_rng.h"

#include <cmath>
#include <cstddef>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#define H3_TORCH_RNG_X86 1
#include <immintrin.h>
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#define CPU_CAPABILITY_AVX2 1
#include "avx_mathfun.h"
namespace {
const float kTwoPi = float(2.0 * 3.14159265358979323846);
void fill16_avx2(float *data) {
    const __m256 u1 = _mm256_sub_ps(_mm256_set1_ps(1.0f), _mm256_loadu_ps(data));
    const __m256 u2 = _mm256_loadu_ps(data + 8);
    const __m256 radius =
        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_set1_ps(-2.0f), log256_ps(u1)));
    const __m256 theta = _mm256_mul_ps(_mm256_set1_ps(kTwoPi), u2);
    __m256 sintheta, costheta;
    sincos256_ps(theta, &sintheta, &costheta);
    const __m256 n1 = _mm256_mul_ps(radius, costheta);
    const __m256 n2 = _mm256_mul_ps(radius, sintheta);
    _mm256_storeu_ps(data, n1);
    _mm256_storeu_ps(data + 8, n2);
}
void normal_fill_avx2(float *data, size_t size, TorchRng &rng) {
    for (size_t i = 0; i < size; ++i) data[i] = rng.uniform();
    for (size_t i = 0; i + 15 < size; i += 16) fill16_avx2(data + i);
    if (size % 16 != 0) {
        float *tail = data + size - 16;
        for (size_t i = 0; i < 16; ++i) tail[i] = rng.uniform();
        fill16_avx2(tail);
    }
}
}  // namespace
#pragma GCC pop_options
#endif

namespace {
void fill16_scalar(float *data) {
    for (int j = 0; j < 8; ++j) {
        const float u1 = 1.0f - data[j];
        const float u2 = data[j + 8];
        const float radius = std::sqrt(-2.0f * std::log(u1));
        const float theta = float(2.0 * 3.14159265358979323846) * u2;
        const float n1 = radius * std::cos(theta);
        const float n2 = radius * std::sin(theta);
        data[j] = n1;
        data[j + 8] = n2;
    }
}
void normal_fill_scalar(float *data, size_t size, TorchRng &rng) {
    if (size < 16) {
        // Short-tensor fallback (not exercised by the H3 noise shapes); this is
        // an approximation of PyTorch's cached-normal scalar helper.
        for (size_t i = 0; i < size; ++i) {
            const double u1 = double(rng.uniform());
            const double u2 = double(rng.uniform());
            data[i] = float(std::sqrt(-2.0 * std::log(1.0 - u2)) *
                            std::cos(2.0 * 3.14159265358979323846 * u1));
        }
        return;
    }
    for (size_t i = 0; i < size; ++i) data[i] = rng.uniform();
    for (size_t i = 0; i + 15 < size; i += 16) fill16_scalar(data + i);
    if (size % 16 != 0) {
        float *tail = data + size - 16;
        for (size_t i = 0; i < 16; ++i) tail[i] = rng.uniform();
        fill16_scalar(tail);
    }
}
}  // namespace

void TorchRng::normal_fill(std::vector<float> &v) {
    if (v.empty()) return;
#if defined(H3_TORCH_RNG_X86)
    static const bool avx2 = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    }();
    if (avx2) {
        normal_fill_avx2(v.data(), v.size(), *this);
        return;
    }
#endif
    normal_fill_scalar(v.data(), v.size(), *this);
}
