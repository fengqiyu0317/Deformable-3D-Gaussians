#include "split_checks.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>

void d3dgs_prefix_launch(const float*, const float*, const float*, const float*, void*,
                         int64_t, int64_t, bool, bool, cudaStream_t);
void d3dgs_mlp_launch(const void*, const float*, const float*, const void*, float*, float*, float*,
                      int64_t, bool, bool, int, int, cudaStream_t);
std::vector<int64_t> d3dgs_mlp_resources(bool, bool, int, int);

namespace {
void prefix_out(torch::Tensor xyz, torch::Tensor time, torch::Tensor weights, torch::Tensor biases,
                torch::Tensor features, bool blender, bool six) {
    using namespace d3dgs_split;
    TORCH_CHECK(!at::GradMode::is_enabled(), "Prefix is inference-only");
    tensor(xyz, xyz, torch::kFloat32);
    TORCH_CHECK(xyz.dim() == 2 && xyz.size(1) == 3 && xyz.size(0) <= INT_MAX, "xyz must be [N,3]");
    const auto stride = time_stride(time, xyz);
    d3dgs_split::weights(weights, biases, xyz, blender, six);
    d3dgs_split::features(features);
    tensor(features, xyz, torch::kFloat16);
    TORCH_CHECK(features.size(0) == xyz.size(0), "Feature row count mismatch");
    const auto rows = xyz.size(0);
    disjoint({span(xyz), span(weights), span(biases), span(time, rows ? (stride ? (rows-1)*stride+1 : 1) : 0)},
             {span(features)});
    if (!rows) return;
    const c10::cuda::CUDAGuard guard(xyz.device());
    d3dgs_prefix_launch(xyz.data_ptr<float>(), time.data_ptr<float>(), weights.data_ptr<float>(),
        biases.data_ptr<float>(), features.data_ptr(), rows, stride, blender, six,
        c10::cuda::getCurrentCUDAStream(xyz.get_device()).stream());
}

void mlp_out(torch::Tensor features, torch::Tensor weights, torch::Tensor biases, torch::Tensor half_weights,
             torch::Tensor dx, torch::Tensor dr, torch::Tensor ds, bool blender, bool six,
             int rows, int threads) {
    using namespace d3dgs_split;
    TORCH_CHECK(!at::GradMode::is_enabled(), "MLP is inference-only");
    TORCH_CHECK((rows == 16 || rows == 32 || rows == 64) && (threads == 128 || threads == 256), "Invalid MLP tile/threads");
    d3dgs_split::features(features);
    d3dgs_split::weights(weights, biases, features, blender, six);
    d3dgs_split::half_weights(half_weights, features);
    outputs(dx, dr, ds, features, six);
    disjoint({span(features), span(weights), span(biases), span(half_weights)}, {span(dx), span(dr), span(ds)});
    if (!features.size(0)) return;
    const c10::cuda::CUDAGuard guard(features.device());
    d3dgs_mlp_launch(features.data_ptr(), weights.data_ptr<float>(), biases.data_ptr<float>(),
        half_weights.data_ptr(), dx.data_ptr<float>(), dr.data_ptr<float>(), ds.data_ptr<float>(),
        features.size(0), blender, six, rows, threads,
        c10::cuda::getCurrentCUDAStream(features.get_device()).stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prefix_out", &prefix_out, "Separate FP32 PE/time MLP to padded FP16 features");
    m.def("mlp_out", &mlp_out, "Standalone MLP and heads from prepared FP16 features");
    m.def("resource_usage", &d3dgs_mlp_resources);
}
