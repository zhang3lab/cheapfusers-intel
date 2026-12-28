// torch_rng.h -- PyTorch CPU randn reproduction used by the VAE posterior sample
// and the H3 target/condition noise.
//
// PyTorch's CPUGeneratorImpl is an MT19937 with a 24-bit uniform.  For >=16
// contiguous float32 elements torch fills all uniforms and then applies its
// AVX2 16-wide Box-Muller with the Cephes/AVX math approximations
// (aten/src/ATen/native/cpu/DistributionTemplates.h + avx_mathfun.h), which is
// reproduced here bit-exactly.  The scalar <16 fallback uses PyTorch's cached
// normal helper with double uniforms and is not reproduced bit-exactly; H3's
// noise draws (condition/target latents and audio) are all >=16 elements.
#pragma once

#include <cstdint>
#include <random>
#include <vector>

struct TorchRng {
    std::mt19937 gen;
    explicit TorchRng(uint64_t seed) : gen(uint32_t(seed)) {}
    float uniform() {
        return float(gen() & 0xffffffu) * (1.0f / float(1u << 24));
    }
    void normal_fill(std::vector<float> &v);
};
