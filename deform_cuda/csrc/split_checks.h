#pragma once
#include <torch/extension.h>
#include <climits>
#include <vector>

namespace d3dgs_split {
struct Span { uintptr_t begin, end; };
inline Span span(const torch::Tensor& t, int64_t count = -1) {
    auto first = reinterpret_cast<uintptr_t>(t.data_ptr());
    return {first, first + (count < 0 ? t.numel() : count) * t.element_size()};
}
inline bool overlaps(Span a, Span b) { return a.begin < b.end && b.begin < a.end; }
inline void disjoint(const std::vector<Span>& inputs, const std::vector<Span>& outputs) {
    for (size_t i = 0; i < outputs.size(); ++i) {
        for (auto input : inputs) TORCH_CHECK(!overlaps(outputs[i], input), "Output overlaps an input");
        for (size_t j = 0; j < i; ++j) TORCH_CHECK(!overlaps(outputs[i], outputs[j]), "Output buffers overlap");
    }
}
inline void tensor(const torch::Tensor& t, const torch::Tensor& ref,
                   torch::ScalarType dtype, bool contiguous = true) {
    TORCH_CHECK(t.is_cuda() && t.device() == ref.device() && t.scalar_type() == dtype &&
                (!contiguous || t.is_contiguous()), "Expected matching CUDA device, dtype and layout");
}
inline int64_t time_stride(const torch::Tensor& time, const torch::Tensor& xyz) {
    tensor(time, xyz, torch::kFloat32, false);
    if (time.numel() == 1) {
        TORCH_CHECK(time.dim() <= 2, "Invalid scalar time shape");
        return 0;
    }
    TORCH_CHECK(time.dim() == 2 && time.size(0) == xyz.size(0) && time.size(1) == 1 && time.stride(0) >= 0,
                "time must be scalar or [N,1] with nonnegative stride");
    return time.stride(0);
}
inline void weights(const torch::Tensor& w, const torch::Tensor& b,
                    const torch::Tensor& ref, bool blender, bool six) {
    tensor(w, ref, torch::kFloat32); tensor(b, ref, torch::kFloat32);
    const int input = blender ? 93 : 84, heads = six ? 13 : 10;
    TORCH_CHECK(w.dim() == 1 && w.numel() == 2 * input * 256 + 7 * 256 * 256 +
                heads * 256 + (blender ? 13 * 256 + 256 * 30 : 0), "Invalid packed FP32 weights");
    TORCH_CHECK(b.dim() == 1 && b.numel() == 8 * 256 + heads + (blender ? 286 : 0), "Invalid biases");
}
inline void features(const torch::Tensor& f) {
    tensor(f, f, torch::kFloat16);
    TORCH_CHECK(f.dim() == 2 && f.size(1) == 96 && f.size(0) <= INT_MAX, "features must be FP16 [N,96]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(f.data_ptr()) % 32 == 0, "WMMA features require 32-byte alignment");
}
inline void half_weights(const torch::Tensor& h, const torch::Tensor& ref) {
    tensor(h, ref, torch::kFloat16);
    TORCH_CHECK(h.dim() == 1 && h.numel() == 2 * 96 * 256 + 7 * 256 * 256 + 16 * 256,
                "Expected FP16 trunk and padded output heads");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(h.data_ptr()) % 32 == 0, "WMMA weights require 32-byte alignment");
}
inline void outputs(const torch::Tensor& dx, const torch::Tensor& dr, const torch::Tensor& ds,
                    const torch::Tensor& ref, bool six) {
    for (const auto& t : {dx, dr, ds}) tensor(t, ref, torch::kFloat32);
    const int64_t rows = ref.size(0);
    TORCH_CHECK((!six && dx.dim() == 2 && dx.size(0) == rows && dx.size(1) == 3) ||
                (six && dx.dim() == 3 && dx.size(0) == rows && dx.size(1) == 4 && dx.size(2) == 4), "Invalid d_xyz shape");
    TORCH_CHECK(dr.dim() == 2 && dr.size(0) == rows && dr.size(1) == 4 &&
                ds.dim() == 2 && ds.size(0) == rows && ds.size(1) == 3, "Invalid rotation/scale shape");
}
}
