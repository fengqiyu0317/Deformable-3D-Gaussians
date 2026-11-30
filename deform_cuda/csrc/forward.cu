#include "device.cuh"
#include <c10/cuda/CUDAException.h>
#include <vector>

void d3dgs_wmma_launch(const d3dgs::Params&, bool, bool, int, bool, cudaStream_t);
std::vector<int64_t> d3dgs_wmma_resources(bool, bool, int, bool);

#ifdef D3DGS_WITH_CUTLASS
void d3dgs_cutlass_launch(const d3dgs::Params&, bool, bool, bool, int, cudaStream_t);
std::vector<int64_t> d3dgs_cutlass_resources(bool, bool, bool, int);
#endif

template <int Rows, bool Blender, bool SixDof>
__global__ __launch_bounds__(d3dgs::kThreads) void d3dgs_deform_f32_kernel(d3dgs::Params p) {
    __shared__ d3dgs::Scratch<Rows, Blender, SixDof> scratch;
    d3dgs::deform_forward_device<Rows, Blender, SixDof>(
        p, scratch, threadIdx.x, blockIdx.x, gridDim.x, d3dgs::CtaSync{});
}

template <int Rows, bool Blender, bool SixDof>
void launch(const d3dgs::Params& p, cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>((p.rows + Rows - 1) / Rows);
    d3dgs_deform_f32_kernel<Rows, Blender, SixDof><<<blocks, d3dgs::kThreads, 0, stream>>>(p);
}

template <int Rows, bool Blender, bool SixDof>
std::vector<int64_t> resources() {
    cudaFuncAttributes attr;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, d3dgs_deform_f32_kernel<Rows, Blender, SixDof>));
    int active;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, d3dgs_deform_f32_kernel<Rows, Blender, SixDof>, d3dgs::kThreads, 0));
    return {attr.numRegs, static_cast<int64_t>(attr.sharedSizeBytes), attr.maxThreadsPerBlock,
            active, static_cast<int64_t>(attr.localSizeBytes)};
}

#define DISPATCH_CASE(ROWS, BLENDER, SE3) \
    if (tile_rows == ROWS && blender == BLENDER && six_dof == SE3)
#define ALL_CASES(OP) \
    OP(4, false, false) OP(8, false, false) OP(16, false, false) \
    OP(4, true, false) OP(8, true, false) OP(16, true, false) \
    OP(4, false, true) OP(8, false, true) OP(16, false, true) \
    OP(4, true, true) OP(8, true, true) OP(16, true, true)

void d3dgs_launch(const float* xyz, const float* time, const float* weights, const float* biases,
                 float* dx, float* dr, float* ds, int64_t rows, int64_t time_stride,
                 bool blender, bool six_dof, int tile_rows, int backend,
                 const void* half_weights, cudaStream_t stream) {
    const d3dgs::Params p{xyz, time, weights, biases, dx, dr, ds, rows, time_stride, half_weights};
    if (backend >= 3) {
        d3dgs_wmma_launch(p, blender, six_dof, tile_rows, backend == 4, stream);
        return;
    }
#ifdef D3DGS_WITH_CUTLASS
    if (backend != 0) {
        d3dgs_cutlass_launch(p, blender, six_dof, backend == 2, tile_rows, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
#endif
    #define RUN(R, B, S) DISPATCH_CASE(R, B, S) { launch<R, B, S>(p, stream); }
    ALL_CASES(RUN)
    #undef RUN
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<int64_t> d3dgs_resources(bool blender, bool six_dof, int tile_rows, int backend) {
    TORCH_CHECK(backend >= 0 && backend <= 4, "Invalid backend");
    if (backend >= 3) {
        TORCH_CHECK(tile_rows == 16 || tile_rows == 32 || tile_rows == 64, "Invalid WMMA tile_rows");
        return d3dgs_wmma_resources(blender, six_dof, tile_rows, backend == 4);
    }
#ifdef D3DGS_WITH_CUTLASS
    if (backend != 0) {
        TORCH_CHECK(tile_rows == 16 || tile_rows == 32 || tile_rows == 64, "Invalid CUTLASS tile_rows");
        return d3dgs_cutlass_resources(blender, six_dof, backend == 2, tile_rows);
    }
#else
    TORCH_CHECK(backend == 0, "Extension was built without CUTLASS");
#endif
    #define QUERY(R, B, S) DISPATCH_CASE(R, B, S) { return resources<R, B, S>(); }
    ALL_CASES(QUERY)
    #undef QUERY
    TORCH_CHECK(false, "Invalid kernel variant");
}
