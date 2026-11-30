#include "wmma_device.cuh"
#include <c10/cuda/CUDAException.h>
#include <vector>

template <int Rows, bool Blender, bool SixDof, bool TensorHeads>
__global__ __launch_bounds__(d3dgs::kThreads) void d3dgs_deform_wmma_kernel(d3dgs::Params p) {
    extern __shared__ __align__(32) unsigned char storage[];
    auto& scratch = *reinterpret_cast<d3dgs::WmmaScratch<Rows, Blender, SixDof>*>(storage);
    d3dgs::deform_forward_device<Rows, Blender, SixDof, d3dgs::CtaSync,
        d3dgs::WmmaTrunkThreads<256, TensorHeads>, d3dgs::WmmaScratch<Rows, Blender, SixDof>,
        256, d3dgs::WmmaHeadsPolicy<TensorHeads>>(
        p, scratch, threadIdx.x, blockIdx.x, gridDim.x, d3dgs::CtaSync{});
}

template <int R, bool B, bool S, bool TensorHeads>
void wmma_launch_variant(const d3dgs::Params& p, cudaStream_t stream) {
    constexpr int bytes = sizeof(d3dgs::WmmaScratch<R, B, S>);
    d3dgs_deform_wmma_kernel<R, B, S, TensorHeads><<<static_cast<unsigned>((p.rows + R - 1) / R),
                                       d3dgs::kThreads, bytes, stream>>>(p);
}

template <int R, bool B, bool S, bool TensorHeads>
std::vector<int64_t> wmma_resources_variant() {
    int device;
    cudaDeviceProp prop;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    TORCH_CHECK(prop.major >= 7, "WMMA requires compute capability >= 7.0");
    constexpr int bytes = sizeof(d3dgs::WmmaScratch<R, B, S>);
    C10_CUDA_CHECK(cudaFuncSetAttribute(d3dgs_deform_wmma_kernel<R, B, S, TensorHeads>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    cudaFuncAttributes attr;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, d3dgs_deform_wmma_kernel<R, B, S, TensorHeads>));
    int active;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, d3dgs_deform_wmma_kernel<R, B, S, TensorHeads>, d3dgs::kThreads, bytes));
    return {attr.numRegs, static_cast<int64_t>(attr.sharedSizeBytes), attr.maxThreadsPerBlock,
            active, static_cast<int64_t>(attr.localSizeBytes), bytes};
}

#define VARIANTS(OP, R) OP(R, false, false) OP(R, false, true) OP(R, true, false) OP(R, true, true)
#define CASES(OP) VARIANTS(OP, 16) VARIANTS(OP, 32) VARIANTS(OP, 64)

void d3dgs_wmma_launch(const d3dgs::Params& p, bool blender, bool six_dof, int tile_rows, bool tensor_heads,
                       cudaStream_t stream) {
    #define RUN(R, B, S) if (tile_rows == R && blender == B && six_dof == S) { if (tensor_heads) wmma_launch_variant<R, B, S, true>(p, stream); else wmma_launch_variant<R, B, S, false>(p, stream); }
    CASES(RUN)
    #undef RUN
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<int64_t> d3dgs_wmma_resources(bool blender, bool six_dof, int tile_rows, bool tensor_heads) {
    #define QUERY(R, B, S) if (tile_rows == R && blender == B && six_dof == S) { if (tensor_heads) return wmma_resources_variant<R, B, S, true>(); return wmma_resources_variant<R, B, S, false>(); }
    CASES(QUERY)
    #undef QUERY
    TORCH_CHECK(false, "Invalid WMMA variant");
}
