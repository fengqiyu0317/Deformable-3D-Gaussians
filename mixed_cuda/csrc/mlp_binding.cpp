#include "mlp_params.h"
#include "../../deform_cuda/csrc/split_checks.h"
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <climits>

namespace {
struct Span { uintptr_t begin, end; };
Span span(const torch::Tensor& t, int64_t elements = -1) {
    const auto first = reinterpret_cast<uintptr_t>(t.data_ptr());
    return {first, first + (elements < 0 ? t.numel() : elements) * t.element_size()};
}
bool overlaps(Span a, Span b) { return a.begin < b.end && b.begin < a.end; }

void forward_out(torch::Tensor ranges, torch::Tensor ids, int W, int H,
    torch::Tensor xy, torch::Tensor rgb, torch::Tensor depths, torch::Tensor conic,
    torch::Tensor background, torch::Tensor color, torch::Tensor depth,
    torch::Tensor T, torch::Tensor contributors,
    torch::Tensor features, torch::Tensor weights, torch::Tensor biases,
    torch::Tensor half_weights, torch::Tensor dx, torch::Tensor dr, torch::Tensor ds,
    bool blender, bool six_dof, int tile_rows, int physical_blocks, int schedule, int deform_threads) {
    TORCH_CHECK(!at::GradMode::is_enabled(), "Mixed kernel is inference-only; use torch.no_grad()");
    TORCH_CHECK(tile_rows == 16 || tile_rows == 32 || tile_rows == 64, "Invalid Mixed tile_rows");
    TORCH_CHECK(physical_blocks >= 0, "physical_blocks must be zero (auto) or positive");
    TORCH_CHECK(schedule == 0 || schedule == 1, "Invalid Mixed schedule");
    TORCH_CHECK(deform_threads == 128 || deform_threads == 256, "Invalid deform_threads");
    TORCH_CHECK(schedule == 0 || deform_threads == 256, "128 deform threads require subgroup schedule");
    TORCH_CHECK(W > 0 && H > 0 && W <= INT_MAX - 15 && H <= INT_MAX - 15 &&
                int64_t(H) * W < INT_MAX, "Invalid image dimensions");
    TORCH_CHECK(features.is_cuda(), "Expected CUDA inputs");
    const auto device = features.device();
    auto check = [device](const torch::Tensor& t, torch::ScalarType dtype, bool contiguous = true) {
        TORCH_CHECK(t.is_cuda() && t.device() == device && t.scalar_type() == dtype &&
                    (!contiguous || t.is_contiguous()), "Mixed inputs/outputs need matching CUDA device, dtype and layout");
    };
    for (const auto& t : {ranges, ids, contributors}) check(t, torch::kInt32);
    for (const auto& t : {xy, rgb, depths, conic, background, color, depth, T, weights, biases, dx, dr, ds})
        check(t, torch::kFloat32);
    check(half_weights, torch::kFloat16);

    const int64_t tiles = int64_t((W + 15) / 16) * ((H + 15) / 16);
    TORCH_CHECK(ranges.dim() == 2 && ranges.size(0) == tiles && ranges.size(1) == 2 &&
                ids.dim() == 1 && ids.numel() <= INT_MAX && xy.dim() == 2 && xy.size(1) == 2,
                "Invalid prepared Raster dimensions");
    const int64_t P = xy.size(0);
    TORCH_CHECK(P <= INT_MAX && rgb.dim() == 2 && rgb.size(0) == P && rgb.size(1) == 3 &&
                depths.dim() == 1 && depths.numel() == P && conic.dim() == 2 &&
                conic.size(0) == P && conic.size(1) == 4 && background.numel() == 3,
                "Invalid prepared Gaussian shapes");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(ranges.data_ptr()) % alignof(uint2) == 0 &&
                reinterpret_cast<uintptr_t>(xy.data_ptr()) % alignof(float2) == 0 &&
                reinterpret_cast<uintptr_t>(conic.data_ptr()) % alignof(float4) == 0 &&
                reinterpret_cast<uintptr_t>(half_weights.data_ptr()) % 32 == 0,
                "Mixed vector/WMMA loads require aligned inputs");
    TORCH_CHECK(color.dim() == 3 && color.size(0) == 3 && color.size(1) == H && color.size(2) == W &&
                depth.numel() == int64_t(H) * W && T.numel() == int64_t(H) * W &&
                contributors.numel() == int64_t(H) * W, "Invalid Raster output shapes");

    d3dgs_split::features(features);
    d3dgs_split::weights(weights, biases, features, blender, six_dof);
    d3dgs_split::half_weights(half_weights, features);
    d3dgs_split::outputs(dx, dr, ds, features, six_dof);
    const int64_t rows = features.size(0);

    std::vector<Span> inputs;
    for (const auto& t : {ranges, ids, xy, rgb, depths, conic, background, features, weights, biases, half_weights})
        inputs.push_back(span(t));
    std::vector<Span> outputs;
    for (const auto& t : {color, depth, T, contributors, dx, dr, ds}) outputs.push_back(span(t));
    for (size_t i = 0; i < outputs.size(); ++i) {
        for (const auto& input_span : inputs)
            TORCH_CHECK(!overlaps(outputs[i], input_span), "Mixed output overlaps an input");
        for (size_t j = 0; j < i; ++j)
            TORCH_CHECK(!overlaps(outputs[i], outputs[j]), "Mixed outputs overlap");
    }
    // ranges/IDs are trusted prepare-stage data. Shape/alias checks do not read
    // device contents; a prepared Mixed call allocates nothing and is graph-safe.
    const c10::cuda::CUDAGuard guard(device);
    d3dgs_mlp_mixed::Raster r{reinterpret_cast<const uint2*>(ranges.data_ptr()),
        reinterpret_cast<const uint32_t*>(ids.data_ptr()), reinterpret_cast<const float2*>(xy.data_ptr()),
        rgb.data_ptr<float>(), depths.data_ptr<float>(), reinterpret_cast<const float4*>(conic.data_ptr()),
        background.data_ptr<float>(), color.data_ptr<float>(), depth.data_ptr<float>(), T.data_ptr<float>(),
        reinterpret_cast<uint32_t*>(contributors.data_ptr()), W, H};
    d3dgs_mlp_mixed::Deform d{features.data_ptr(), weights.data_ptr<float>(),
        biases.data_ptr<float>(), half_weights.data_ptr(), dx.data_ptr<float>(), dr.data_ptr<float>(),
        ds.data_ptr<float>(), rows};
    d3dgs_mlp_mixed::launch(r, d, blender, six_dof, tile_rows, physical_blocks, schedule, deform_threads,
                        c10::cuda::getCurrentCUDAStream(features.get_device()).stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_out", &forward_out, "One launch: exact prepared Raster + independent prepared-feature MLP/heads");
    m.def("resource_usage", &d3dgs_mlp_mixed::resources);
}
