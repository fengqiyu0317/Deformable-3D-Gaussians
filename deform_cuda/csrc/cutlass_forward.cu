#include "cutlass_device.cuh"
#include <c10/cuda/CUDAException.h>
#include <vector>

template <int Rows, bool Blender, bool SixDof, bool TensorCore>
__global__ __launch_bounds__(d3dgs::kThreads) void d3dgs_deform_cutlass_kernel(d3dgs::Params p) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto& scratch = *reinterpret_cast<d3dgs::CutlassScratch<Rows, Blender, SixDof, TensorCore>*>(storage);
    d3dgs::deform_forward_device<Rows, Blender, SixDof, d3dgs::CtaSync, d3dgs::CutlassTrunk<TensorCore>>(
        p, scratch, threadIdx.x, blockIdx.x, gridDim.x, d3dgs::CtaSync{});
}

template <int R, bool B, bool S, bool T>
void launch(const d3dgs::Params& p, cudaStream_t stream) {
    constexpr int bytes = sizeof(d3dgs::CutlassScratch<R, B, S, T>);
    d3dgs_deform_cutlass_kernel<R, B, S, T><<<static_cast<unsigned>((p.rows + R - 1) / R),
                                        d3dgs::kThreads, bytes, stream>>>(p);
}

template <int R, bool B, bool S, bool T>
std::vector<int64_t> resources() {
    constexpr int bytes = sizeof(d3dgs::CutlassScratch<R, B, S, T>);
    // Called once when constructing an adapter, before forward/graph capture.
    C10_CUDA_CHECK(cudaFuncSetAttribute(d3dgs_deform_cutlass_kernel<R, B, S, T>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    cudaFuncAttributes attr;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, d3dgs_deform_cutlass_kernel<R, B, S, T>));
    int active;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, d3dgs_deform_cutlass_kernel<R, B, S, T>, d3dgs::kThreads, bytes));
    return {attr.numRegs, static_cast<int64_t>(attr.sharedSizeBytes), attr.maxThreadsPerBlock,
            active, static_cast<int64_t>(attr.localSizeBytes), bytes};
}

#define VARIANTS(OP, R) \
    OP(R, false, false, false) OP(R, false, true, false) OP(R, true, false, false) OP(R, true, true, false) \
    OP(R, false, false, true) OP(R, false, true, true) OP(R, true, false, true) OP(R, true, true, true)
#define CASES(OP) VARIANTS(OP, 16) VARIANTS(OP, 32) VARIANTS(OP, 64)

void d3dgs_cutlass_launch(const d3dgs::Params& p, bool blender, bool six_dof, bool tensor, int tile_rows,
                          cudaStream_t stream) {
    #define RUN(R, B, S, T) if (tile_rows == R && blender == B && six_dof == S && tensor == T) launch<R, B, S, T>(p, stream);
    CASES(RUN)
    #undef RUN
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<int64_t> d3dgs_cutlass_resources(bool blender, bool six_dof, bool tensor, int tile_rows) {
    #define QUERY(R, B, S, T) if (tile_rows == R && blender == B && six_dof == S && tensor == T) return resources<R, B, S, T>();
    CASES(QUERY)
    #undef QUERY
    TORCH_CHECK(false, "Invalid CUTLASS variant");
}
