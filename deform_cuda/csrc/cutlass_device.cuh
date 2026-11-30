#pragma once

#include "device.cuh"
#include <cutlass/cutlass.h>
#include <cutlass/gemm/warp/mma_simt.h>
#include <cutlass/gemm/warp/mma_simt_policy.h>
#include <cutlass/gemm/warp/default_mma_tensor_op.h>
#include <cutlass/layout/tensor_op_multiplicand_sm75.h>

namespace d3dgs {
// A full 256-channel tile uses 8 warps, each owning all 16 rows x 32 columns.
// In-place hidden storage is safe: all K chunks finish before accumulators store.
template <int Rows, bool TensorCore>
struct CutlassTypes;

template <int Rows>
struct CutlassTypes<Rows, false> {
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::RowMajor;
    using Mma = cutlass::gemm::warp::MmaSimt<
        cutlass::gemm::GemmShape<Rows, 32, 8>, float, LayoutA, float, LayoutB,
        float, cutlass::layout::RowMajor,
        cutlass::gemm::warp::MmaSimtPolicy<cutlass::MatrixShape<4, 8>,
                                        cutlass::layout::RowMajor, cutlass::gemm::GemmShape<1, 1, 1>>>;
    static constexpr int kSteps = 32;
    static constexpr int kStage = 32;
    // Padding avoids banks repeating across the SIMT lane-row groups.
    static LayoutA __device__ layout_a() { return LayoutA(kStage + 1); }
    static LayoutB __device__ layout_b() { return LayoutB(kWidth); }
};

template <int Rows>
struct CutlassTypes<Rows, true> {
    using LayoutA = cutlass::layout::RowMajorTensorOpMultiplicandCrosswise<32, 32>;
    using LayoutB = cutlass::layout::RowMajorTensorOpMultiplicandCongruous<32, 32>;
    using Mma = typename cutlass::gemm::warp::DefaultMmaTensorOp<
        cutlass::gemm::GemmShape<Rows, 32, 8>, cutlass::gemm::GemmShape<16, 8, 8>,
        float, LayoutA, float, LayoutB, float, cutlass::layout::RowMajor,
        cutlass::arch::OpMultiplyAddFastF32>::Type;
    static constexpr int kSteps = 4;
    static constexpr int kStage = 32;
    static LayoutA __device__ layout_a() { return LayoutA(kStage); }
    static LayoutB __device__ layout_b() { return LayoutB(kWidth); }
};

template <int Rows, bool Blender, bool SixDof, bool TensorCore>
struct CutlassScratch {
    static constexpr int kHiddenStride = kWidth;
    static constexpr int kInput = Blender ? 93 : 84;
    static constexpr int kHeads = SixDof ? 13 : 10;
    static constexpr int kStage = CutlassTypes<Rows, TensorCore>::kStage;
    float encoded[Rows * kInput];
    float hidden[1][Rows * kWidth];
    float heads[Rows * kHeads];
    alignas(16) float a[Rows * (kStage + 1)];
    alignas(16) float b[kStage * kWidth];
};

template <bool TensorCore>
struct CutlassTrunk {
    static constexpr int kFinalBuffer = 0;
    template <int Rows, int Input, typename Storage, typename SyncPolicy>
    __device__ __forceinline__ static void run(const Params& p, Storage& s, int tid,
                                             const SyncPolicy& sync) {
        using Types = CutlassTypes<Rows, TensorCore>;
        constexpr int Stage = Types::kStage;
        using Mma = typename Types::Mma;
        using LayoutC = cutlass::layout::RowMajor;
        const int warp = tid / 32, lane = tid % 32;
        const auto layout_a = Types::layout_a();
        const auto layout_b = Types::layout_b();
        Mma mma;
        const float* weight = p.weights;
        #pragma unroll 1
        for (int layer = 0; layer < 8; ++layer) {
            const int columns = layer == 0 ? Input : (layer == 5 ? Input + kWidth : kWidth);
            typename Mma::FragmentC accum;
            accum.clear();
            #pragma unroll 1
            for (int kb = 0; kb < columns; kb += Stage) {
                for (int e = tid; e < Rows * Stage; e += kThreads) {
                    const int row = e / Stage, k = e % Stage, column = kb + k;
                    float value = 0.0f;
                    if (column < columns) {
                        if (layer == 0) value = s.encoded[row * Input + column];
                        else if (layer == 5 && column < Input) value = s.encoded[row * Input + column];
                        else value = s.hidden[0][row * kWidth + column - (layer == 5 ? Input : 0)];
                    }
                    s.a[layout_a(cutlass::MatrixCoord(row, k))] = value;
                }
                for (int e = tid; e < Stage * kWidth; e += kThreads) {
                    const int k = e / kWidth, column = e % kWidth;
                    s.b[layout_b(cutlass::MatrixCoord(k, column))] = kb + k < columns
                        ? __ldg(weight + (kb + k) * kWidth + column) : 0.0f;
                }
                sync.sync();
                typename Mma::IteratorA it_a(cutlass::TensorRef<float, typename Types::LayoutA>(s.a, layout_a), lane);
                typename Mma::IteratorB it_b(cutlass::TensorRef<float, typename Types::LayoutB>(s.b, layout_b), lane);
                it_b.add_tile_offset(cutlass::MatrixCoord(0, warp));
                #pragma unroll 1
                for (int step = 0; step < Types::kSteps; ++step) {
                    typename Mma::FragmentA a;
                    typename Mma::FragmentB b;
                    typename Mma::TransformedFragmentA ta;
                    typename Mma::TransformedFragmentB tb;
                    it_a.load(a);
                    it_b.load(b);
                    mma.transform(ta, tb, a, b);
                    mma(accum, ta, tb, accum);
                    ++it_a;
                    ++it_b;
                }
                sync.sync();
            }
            typename Mma::IteratorC it_c(cutlass::TensorRef<float, LayoutC>(s.hidden[0], LayoutC(kWidth)), lane);
            it_c.add_tile_offset(cutlass::MatrixCoord(0, warp));
            it_c.store(accum);
            sync.sync();
            for (int e = tid; e < Rows * kWidth; e += kThreads)
                s.hidden[0][e] = relu(s.hidden[0][e] + p.biases[layer * kWidth + e % kWidth]);
            sync.sync();
            weight += columns * kWidth;
        }
    }
};
}  // namespace d3dgs
