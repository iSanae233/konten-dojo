// Upstream dispatch uses GCC builtins. Only the second gemm.cpp object needs /arch:AVX2.
#include "mikiri/core/gemm.hpp"
#include <intrin.h>
#include <windows.h>

namespace mikiri {
using Kernel = decltype(linear_f32);
Kernel linear_f32_baseline;
Kernel linear_f32_avx2;

static Kernel* select_kernel() {
    int cpu[4];
    __cpuid(cpu, 1);
    const bool fma = (cpu[2] & (1 << 12)) != 0;
    return fma && IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE)
        ? linear_f32_avx2 : linear_f32_baseline;
}

void linear_f32(int32_t m, int32_t n, int32_t k, const float* a, const TensorView& b,
                const float* bias, float* c, bool add) {
    static const auto kernel = select_kernel();
    kernel(m, n, k, a, b, bias, c, add);
}
}  // namespace mikiri
