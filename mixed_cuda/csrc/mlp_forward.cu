// Exact raster for frame i + prepared-feature MLP/heads for frame i+1.
// Graphdeco's research LICENSE applies to the included raster leaf.
#include "mlp_params.h"
#include "../../deform_cuda/csrc/mlp_device.cuh"
#include "../../submodules/depth-diff-gaussian-rasterization/cuda_rasterizer/raster_leaf.cuh"
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <climits>

namespace d3dgs_mlp_mixed {
template <int Threads>
struct DeformSync {
    __device__ __forceinline__ void sync() const {
        asm volatile("bar.sync 2, %0;" : : "n"(Threads) : "memory");
    }
};

template <int Rows, bool Blender, bool SixDof>
struct alignas(32) Scratch {
    CudaRasterizer::Leaf::Scratch raster;
    d3dgs::MlpScratch<Rows, Blender, SixDof> deform;
};

template <int Rows, bool Blender, bool SixDof, int DeformThreads, bool TensorHeads>
__global__ __launch_bounds__(256 + DeformThreads) void d3dgs_mixed_exact_mlp_kernel(Raster r, Deform d) {
    extern __shared__ __align__(32) unsigned char storage[];
    auto& scratch = *reinterpret_cast<Scratch<Rows, Blender, SixDof>*>(storage);
    // Both groups are warp-aligned and own distinct barriers and shared regions.
    // There is no CTA-wide barrier: either subgroup may finish before its partner.
    const int tid = threadIdx.x;
    if (tid < 256) {
        const int gx = (r.width + 15) / 16, gy = (r.height + 15) / 16;
        CudaRasterizer::Leaf::render_leaf_device<3, false>(
            r.ranges, r.ids, r.width, r.height, r.xy, r.rgb, r.depths, r.conic,
            r.T, r.contributors, r.background, r.color, r.depth,
            gx, gy, blockIdx.x, gridDim.x, gx * gy, tid,
            scratch.raster, CudaRasterizer::Leaf::SubgroupSync{1});
    } else {
        d3dgs::Params p{nullptr, nullptr, d.weights, d.biases, d.dx, d.dr, d.ds,
                        d.rows, 0, d.half_weights};
        d3dgs::deform_mlp_device<Rows, Blender, SixDof, DeformThreads>(
            p, static_cast<const half*>(d.features), scratch.deform, tid - 256,
            blockIdx.x, gridDim.x, DeformSync<DeformThreads>{});
    }
}

template <int Rows, bool Blender, bool SixDof, bool TensorHeads>
__global__ __launch_bounds__(256) void d3dgs_mixed_exact_mlp_cta_kernel(Raster r, Deform d) {
    extern __shared__ __align__(32) unsigned char storage[];
    const int gx = (r.width + 15) / 16, gy = (r.height + 15) / 16;
    const int64_t raster_tiles = int64_t(gx) * gy;
    const int64_t deform_tiles = (d.rows + Rows - 1) / Rows;
    const int64_t total = raster_tiles + deform_tiles;
    // Weighted interleave assigns every logical task exactly once. A CTA is
    // uniformly Raster or Deform and reuses one shared-memory region, so the
    // deform task retains its original 256-thread block resource configuration.
    for (int64_t job = blockIdx.x; job < total; job += gridDim.x) {
        const int64_t before = job * deform_tiles / total;
        const bool is_deform = (job + 1) * deform_tiles / total != before;
        if (is_deform) {
            auto& scratch = *reinterpret_cast<d3dgs::MlpScratch<Rows, Blender, SixDof>*>(storage);
            d3dgs::Params p{nullptr, nullptr, d.weights, d.biases, d.dx, d.dr, d.ds,
                            d.rows, 0, d.half_weights};
            // A stride equal to all deform tiles limits this invocation to one.
            d3dgs::deform_mlp_device<Rows, Blender, SixDof, 256>(
                p, static_cast<const half*>(d.features), scratch, threadIdx.x,
                before, deform_tiles, d3dgs::CtaSync{});
        } else {
            auto& scratch = *reinterpret_cast<CudaRasterizer::Leaf::Scratch*>(storage);
            const int tile = job - before;
            CudaRasterizer::Leaf::render_leaf_device<3, false>(
                r.ranges, r.ids, r.width, r.height, r.xy, r.rgb, r.depths, r.conic,
                r.T, r.contributors, r.background, r.color, r.depth,
                gx, gy, tile, 1, tile + 1, threadIdx.x, scratch, CudaRasterizer::Leaf::CtaSync{});
        }
        // All lanes converge before the next task reuses this shared region.
        __syncthreads();
    }
}

template <int Rows, bool Blender, bool SixDof, int DeformThreads, bool TensorHeads>
void launch_variant(const Raster& r, const Deform& d, int blocks, cudaStream_t stream) {
    constexpr int bytes = sizeof(Scratch<Rows, Blender, SixDof>);
    if (!blocks) {
        const int raster_tiles = ((r.width + 15) / 16) * ((r.height + 15) / 16);
        const int deform_tiles = (d.rows + Rows - 1) / Rows;
        blocks = deform_tiles ? std::min(raster_tiles, deform_tiles) : raster_tiles;
    }
    d3dgs_mixed_exact_mlp_kernel<Rows, Blender, SixDof, DeformThreads, TensorHeads>
        <<<blocks, 256 + DeformThreads, bytes, stream>>>(r, d);
}

template <int Rows, bool Blender, bool SixDof, bool TensorHeads>
void launch_cta_variant(const Raster& r, const Deform& d, int blocks, cudaStream_t stream) {
    constexpr int deform_bytes = sizeof(d3dgs::MlpScratch<Rows, Blender, SixDof>);
    constexpr int bytes = deform_bytes > sizeof(CudaRasterizer::Leaf::Scratch)
        ? deform_bytes : sizeof(CudaRasterizer::Leaf::Scratch);
    const int64_t total = int64_t((r.width + 15) / 16) * ((r.height + 15) / 16) + (d.rows + Rows - 1) / Rows;
    if (!blocks) blocks = static_cast<int>(std::min<int64_t>(total, INT_MAX));
    d3dgs_mixed_exact_mlp_cta_kernel<Rows, Blender, SixDof, TensorHeads><<<blocks, 256, bytes, stream>>>(r, d);
}

template <int Rows, bool Blender, bool SixDof, int DeformThreads, bool TensorHeads>
std::vector<int64_t> resources_variant(int schedule) {
    int device, active;
    cudaDeviceProp prop;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    TORCH_CHECK(prop.major >= 7, "Mixed WMMA requires compute capability >= 7.0");
    const int bytes = schedule == 0 ? sizeof(Scratch<Rows, Blender, SixDof>)
        : std::max(sizeof(d3dgs::MlpScratch<Rows, Blender, SixDof>), sizeof(CudaRasterizer::Leaf::Scratch));
    const int threads = schedule == 0 ? 256 + DeformThreads : 256;
    const void* kernel = schedule == 0 ? reinterpret_cast<const void*>(d3dgs_mixed_exact_mlp_kernel<Rows, Blender, SixDof, DeformThreads, TensorHeads>)
        : reinterpret_cast<const void*>(d3dgs_mixed_exact_mlp_cta_kernel<Rows, Blender, SixDof, TensorHeads>);
    TORCH_CHECK(bytes <= prop.sharedMemPerBlockOptin, "Mixed scratch exceeds device shared memory");
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    cudaFuncAttributes attr;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, kernel, threads, bytes));
    TORCH_CHECK(active > 0, "Mixed variant cannot reside on this device");
    return {attr.numRegs, static_cast<int64_t>(attr.sharedSizeBytes), attr.maxThreadsPerBlock,
            active, static_cast<int64_t>(attr.localSizeBytes), bytes, prop.multiProcessorCount, threads};
}

#define VARIANTS(OP, R) OP(R, false, false) OP(R, false, true) OP(R, true, false) OP(R, true, true)
#define CASES(OP) VARIANTS(OP, 16) VARIANTS(OP, 32) VARIANTS(OP, 64)
template <bool TensorHeads>
void launch_policy(const Raster& r, const Deform& d, bool blender, bool six_dof,
            int tile_rows, int blocks, int schedule, int deform_threads, cudaStream_t stream) {
    #define RUN(R, B, S) if (tile_rows == R && blender == B && six_dof == S) { if (schedule == 0) { if (deform_threads == 128) launch_variant<R, B, S, 128, TensorHeads>(r, d, blocks, stream); else launch_variant<R, B, S, 256, TensorHeads>(r, d, blocks, stream); } else launch_cta_variant<R, B, S, TensorHeads>(r, d, blocks, stream); return; }
    CASES(RUN)
    #undef RUN
    TORCH_CHECK(false, "Invalid Mixed WMMA variant");
}
void launch(const Raster& r, const Deform& d, bool blender, bool six_dof,
            int tile_rows, int blocks, int schedule, int deform_threads, cudaStream_t stream) {
    launch_policy<true>(r, d, blender, six_dof, tile_rows, blocks, schedule, deform_threads, stream);
}
template <bool TensorHeads>
std::vector<int64_t> resources_policy(bool blender, bool six_dof, int tile_rows, int schedule, int deform_threads) {
    #define QUERY(R, B, S) if (tile_rows == R && blender == B && six_dof == S) { if (deform_threads == 128) return resources_variant<R, B, S, 128, TensorHeads>(schedule); return resources_variant<R, B, S, 256, TensorHeads>(schedule); }
    CASES(QUERY)
    #undef QUERY
    TORCH_CHECK(false, "Invalid Mixed WMMA variant");
}
std::vector<int64_t> resources(bool blender, bool six_dof, int tile_rows, int schedule, int deform_threads) {
    TORCH_CHECK(schedule == 0 || schedule == 1, "Invalid Mixed schedule");
    TORCH_CHECK(deform_threads == 128 || deform_threads == 256, "Invalid deform_threads");
    TORCH_CHECK(schedule == 0 || deform_threads == 256, "128 deform threads require subgroup schedule");
    return resources_policy<true>(blender, six_dof, tile_rows, schedule, deform_threads);
}
}
