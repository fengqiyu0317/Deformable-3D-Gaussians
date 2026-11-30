#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAException.h>
#include <limits>
#include <vector>

void d3dgs_launch(const float*, const float*, const float*, const float*,
                 float*, float*, float*, int64_t, int64_t, bool, bool, int, int, const void*, cudaStream_t);
std::vector<int64_t> d3dgs_resources(bool, bool, int, int);

namespace {
void check_tensor(const torch::Tensor& t, const torch::Tensor& x, const char* name,
                  bool contiguous = true) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32,
                name, " must be CUDA float32");
    TORCH_CHECK(t.device() == x.device(), name, " is on a different device");
    TORCH_CHECK(!contiguous || t.is_contiguous(), name, " must be contiguous");
}

struct Range { uintptr_t begin, end; };
Range storage_range(const torch::Tensor& t, int64_t span = -1) {
    auto begin = reinterpret_cast<uintptr_t>(t.data_ptr());
    return {begin, begin + static_cast<uintptr_t>(span < 0 ? t.numel() : span) * t.element_size()};
}
bool overlaps(Range a, Range b) {
    return a.begin < b.end && b.begin < a.end;
}

void forward_impl(torch::Tensor xyz, torch::Tensor time, torch::Tensor weights,
                 torch::Tensor biases, torch::Tensor dx, torch::Tensor dr,
                 torch::Tensor ds, bool blender, bool six_dof, int tile_rows, int backend,
                 torch::Tensor half_weights = torch::Tensor()) {
    TORCH_CHECK(backend >= 0 && backend <= 4, "Invalid backend");
#ifndef D3DGS_WITH_CUTLASS
    TORCH_CHECK(backend == 0 || backend >= 3, "Extension was built without CUTLASS");
#endif
    TORCH_CHECK(backend == 0 ? (tile_rows == 4 || tile_rows == 8 || tile_rows == 16)
                           : (tile_rows == 16 || tile_rows == 32 || tile_rows == 64), "Invalid tile_rows");
    TORCH_CHECK(xyz.dim() == 2 && xyz.size(1) == 3, "xyz must have shape [N,3]");
    check_tensor(xyz, xyz, "xyz");
    const auto rows = xyz.size(0);
    TORCH_CHECK(rows <= std::numeric_limits<int>::max(), "Too many Gaussians");
    check_tensor(time, xyz, "time", false);
    int64_t time_stride = 0;
    if (time.numel() == 1) {
        TORCH_CHECK(time.dim() <= 2, "Invalid scalar time shape");
    } else {
        TORCH_CHECK(time.dim() == 2 && time.size(0) == rows && time.size(1) == 1,
                    "time must be scalar, [1,1] or [N,1]");
        time_stride = time.stride(0);
        TORCH_CHECK(time_stride >= 0, "Negative time strides are unsupported");
    }
    check_tensor(weights, xyz, "weights");
    check_tensor(biases, xyz, "biases");
    const int input = blender ? 93 : 84;
    const int heads = six_dof ? 13 : 10;
    const int trunk_weights = 2 * input * 256 + 7 * 256 * 256;
    TORCH_CHECK(weights.dim() == 1 && weights.numel() == trunk_weights + heads * 256 +
                (blender ? 13 * 256 + 256 * 30 : 0), "Invalid packed weights");
    TORCH_CHECK(biases.dim() == 1 && biases.numel() == 8 * 256 + heads +
                (blender ? 256 + 30 : 0), "Invalid packed biases");
    if (backend >= 3) {
        TORCH_CHECK(half_weights.defined() && half_weights.is_cuda() &&
                    half_weights.scalar_type() == torch::kFloat16 &&
                    half_weights.device() == xyz.device() && half_weights.is_contiguous(),
                    "WMMA weights must be contiguous CUDA float16 on the input device");
        TORCH_CHECK(half_weights.dim() == 1 && half_weights.numel() == 2 * 96 * 256 + 7 * 256 * 256 + (backend == 4 ? 16 * 256 : 0),
                    "Invalid packed WMMA weights");
    }
    check_tensor(dx, xyz, "d_xyz");
    check_tensor(dr, xyz, "d_rotation");
    check_tensor(ds, xyz, "d_scaling");
    TORCH_CHECK((!six_dof && dx.dim() == 2 && dx.size(0) == rows && dx.size(1) == 3) ||
                (six_dof && dx.dim() == 3 && dx.size(0) == rows && dx.size(1) == 4 && dx.size(2) == 4),
                "Invalid d_xyz shape");
    TORCH_CHECK(dr.dim() == 2 && dr.size(0) == rows && dr.size(1) == 4, "Invalid d_rotation shape");
    TORCH_CHECK(ds.dim() == 2 && ds.size(0) == rows && ds.size(1) == 3, "Invalid d_scaling shape");
    if (!rows) return;

    // Reject overlapping caller-owned buffers before launching (also graph-safe).
    std::vector<Range> inputs = {storage_range(xyz), storage_range(weights), storage_range(biases),
                                storage_range(time, time_stride ? (rows - 1) * time_stride + 1 : 1)};
    if (backend >= 3) inputs.push_back(storage_range(half_weights));
    std::vector<Range> outputs = {storage_range(dx), storage_range(dr), storage_range(ds)};
    for (size_t i = 0; i < outputs.size(); ++i) {
        for (auto input_range : inputs)
            TORCH_CHECK(!overlaps(outputs[i], input_range), "Output overlaps an input");
        for (size_t j = 0; j < i; ++j)
            TORCH_CHECK(!overlaps(outputs[i], outputs[j]), "Output buffers overlap");
    }
    const c10::cuda::CUDAGuard guard(xyz.device());
    d3dgs_launch(xyz.data_ptr<float>(), time.data_ptr<float>(), weights.data_ptr<float>(),
                biases.data_ptr<float>(), dx.data_ptr<float>(), dr.data_ptr<float>(),
                ds.data_ptr<float>(), rows, time_stride, blender, six_dof, tile_rows, backend,
                backend >= 3 ? half_weights.data_ptr() : nullptr,
                c10::cuda::getCurrentCUDAStream(xyz.get_device()).stream());
}

void forward_out(torch::Tensor xyz, torch::Tensor time, torch::Tensor weights,
                 torch::Tensor biases, torch::Tensor dx, torch::Tensor dr,
                 torch::Tensor ds, bool blender, bool six_dof, int tile_rows, int backend) {
    TORCH_CHECK(backend < 3, "Use forward_wmma_out for WMMA packed weights");
    forward_impl(xyz, time, weights, biases, dx, dr, ds, blender, six_dof, tile_rows, backend);
}

void forward_wmma_out(torch::Tensor xyz, torch::Tensor time, torch::Tensor weights,
                      torch::Tensor biases, torch::Tensor half_weights, torch::Tensor dx,
                      torch::Tensor dr, torch::Tensor ds, bool blender, bool six_dof, int tile_rows) {
    forward_impl(xyz, time, weights, biases, dx, dr, ds, blender, six_dof, tile_rows, 3, half_weights);
}
void forward_wmma_tail_out(torch::Tensor xyz, torch::Tensor time, torch::Tensor weights,
                      torch::Tensor biases, torch::Tensor half_weights, torch::Tensor dx,
                      torch::Tensor dr, torch::Tensor ds, bool blender, bool six_dof, int tile_rows) {
    forward_impl(xyz, time, weights, biases, dx, dr, ds, blender, six_dof, tile_rows, 4, half_weights);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_out", &forward_out, "Single-launch FP32 deformation (inference only)");
    m.def("forward_wmma_out", &forward_wmma_out, "Single-launch FP16 WMMA deformation (FP32 accumulation/outputs)");
    m.def("forward_wmma_tail_out", &forward_wmma_tail_out, "FP16 trunk and output heads, FP32 accumulation/outputs");
    m.def("resource_usage", &d3dgs_resources);
}
