#include "mlp_device.cuh"
#include <c10/cuda/CUDAException.h>
#include <vector>

template <bool B, bool S>
__global__ __launch_bounds__(256) void d3dgs_deform_prefix_kernel(d3dgs::Params p, half* features) {
    __shared__ d3dgs::PrefixScratch<16, B, S> scratch;
    d3dgs::deform_prefix_device<16, B, S>(p, scratch, features, threadIdx.x, blockIdx.x * 16LL);
}

template <int R, bool B, bool S, int T>
__global__ __launch_bounds__(T) void d3dgs_deform_mlp_kernel(d3dgs::Params p, const half* features) {
    extern __shared__ __align__(32) unsigned char storage[];
    auto& scratch = *reinterpret_cast<d3dgs::MlpScratch<R, B, S>*>(storage);
    d3dgs::deform_mlp_device<R, B, S, T>(p, features, scratch, threadIdx.x,
                                       blockIdx.x, gridDim.x, d3dgs::CtaSync{});
}

template <int R, bool B, bool S, int T>
void launch_mlp(const d3dgs::Params& p, const half* features, cudaStream_t stream) {
    constexpr int bytes = sizeof(d3dgs::MlpScratch<R, B, S>);
    d3dgs_deform_mlp_kernel<R, B, S, T><<<static_cast<unsigned>((p.rows+R-1)/R), T, bytes, stream>>>(p, features);
}

template <int R, bool B, bool S, int T>
std::vector<int64_t> mlp_resources() {
    constexpr int bytes = sizeof(d3dgs::MlpScratch<R, B, S>);
    cudaFuncAttributes attr;
    int active;
    C10_CUDA_CHECK(cudaFuncSetAttribute(d3dgs_deform_mlp_kernel<R, B, S, T>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, d3dgs_deform_mlp_kernel<R, B, S, T>));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, d3dgs_deform_mlp_kernel<R, B, S, T>, T, bytes));
    TORCH_CHECK(active > 0, "MLP variant cannot reside on this device");
    return {attr.numRegs, static_cast<int64_t>(attr.sharedSizeBytes), attr.maxThreadsPerBlock,
            active, static_cast<int64_t>(attr.localSizeBytes), bytes};
}

#define VARIANTS(OP, R) OP(R, false, false) OP(R, false, true) OP(R, true, false) OP(R, true, true)
#define CASES(OP) VARIANTS(OP, 16) VARIANTS(OP, 32) VARIANTS(OP, 64)

void d3dgs_prefix_launch(const float* xyz, const float* time, const float* weights, const float* biases,
                         void* output, int64_t count, int64_t stride, bool blender, bool six, cudaStream_t stream) {
    d3dgs::Params p{xyz, time, weights, biases, nullptr, nullptr, nullptr, count, stride};
    half* features = static_cast<half*>(output);
    #define PREFIX(R, B, S) if (blender == B && six == S) d3dgs_deform_prefix_kernel<B, S><<<static_cast<unsigned>((p.rows+15)/16), 256, 0, stream>>>(p, features);
    VARIANTS(PREFIX, 16)
    #undef PREFIX
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void d3dgs_mlp_launch(const void* input, const float* weights, const float* biases, const void* half_weights,
                      float* dx, float* dr, float* ds, int64_t count, bool blender, bool six,
                      int rows, int threads, cudaStream_t stream) {
    d3dgs::Params p{nullptr, nullptr, weights, biases, dx, dr, ds, count, 0, half_weights};
    const half* features = static_cast<const half*>(input);
    #define RUN(R, B, S) if (rows == R && blender == B && six == S) { if (threads == 128) launch_mlp<R, B, S, 128>(p, features, stream); else launch_mlp<R, B, S, 256>(p, features, stream); return; }
    CASES(RUN)
    #undef RUN
    TORCH_CHECK(false, "Invalid MLP variant");
}

std::vector<int64_t> d3dgs_mlp_resources(bool blender, bool six, int rows, int threads) {
    TORCH_CHECK(threads == 128 || threads == 256, "MLP threads must be 128 or 256");
    #define QUERY(R, B, S) if (rows == R && blender == B && six == S) { if (threads == 128) return mlp_resources<R, B, S, 128>(); return mlp_resources<R, B, S, 256>(); }
    CASES(QUERY)
    #undef QUERY
    TORCH_CHECK(false, "Invalid MLP variant");
}
