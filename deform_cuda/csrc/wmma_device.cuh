#pragma once

#include "device.cuh"
#include <cuda_fp16.h>
#include <mma.h>
#include <type_traits>

namespace d3dgs {

// Original features are retained in [0,96); current hidden activation in
// [96,352). Padding makes both ordinary and skip inputs WMMA-compatible.
// Skewed rows reduce shared-memory bank conflicts while preserving alignment.
template <int Rows, bool Blender, bool SixDof>
struct WmmaScratch {
    static constexpr int kInput = Blender ? 93 : 84;
    static constexpr int kHeads = SixDof ? 13 : 10;
    static constexpr int kPaddedInput = 96;
    static constexpr int kActivationStride = kPaddedInput + kWidth + 8;
    static constexpr int kHiddenStride = kWidth + 8;
    float encoded[Rows * kInput];
    alignas(32) float hidden[1][Rows * kHiddenStride];
    float heads[Rows * kHeads];
    alignas(32) half activated[Rows * kActivationStride];
};

template <int Threads = kThreads, bool TensorHeads = false, bool Prepared = false>
struct WmmaTrunkThreads {
    static_assert(Threads == 128 || Threads == 256, "WMMA supports 4 or 8 warps");
    static constexpr int kFinalBuffer = 0;
    template <int Rows, int Input, typename Storage, typename SyncPolicy>
    __device__ __forceinline__ static void run(const Params& p, Storage& s, int tid,
                                             const SyncPolicy& sync) {
        namespace wmma = nvcuda::wmma;
        constexpr int Padded = Storage::kPaddedInput;
        constexpr int Stride = Storage::kActivationStride;
        constexpr int HiddenStride = Storage::kHiddenStride;
        if constexpr (!Prepared) {
            for (int e = tid; e < Rows * Padded; e += Threads) {
                const int row = e / Padded, column = e % Padded;
                s.activated[row * Stride + column] =
                    __float2half_rn(column < Input ? s.encoded[row * Input + column] : 0.0f);
            }
            sync.sync();
        }
        const half* weight = static_cast<const half*>(p.half_weights);
        constexpr int WarpColumns = (Threads / 32) * 16;
        #pragma unroll 1
        for (int layer = 0; layer < 8; ++layer) {
            const int columns = layer == 0 ? Padded : (layer == 5 ? Padded + kWidth : kWidth);
            const int offset = layer == 0 || layer == 5 ? 0 : Padded;
            // Four warps visit two pairs of column tiles; eight warps visit
            // one pair. Each of the 256 outputs keeps its original K order.
            #pragma unroll 1
            for (int group = 0; group < 128 / WarpColumns; ++group) {
                const int column = (tid / 32) * 16 + group * WarpColumns;
                #pragma unroll 1
                for (int row = 0; row < Rows; row += 16) {
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
                    wmma::fill_fragment(acc0, 0.0f);
                    wmma::fill_fragment(acc1, 0.0f);
                    #pragma unroll 1
                    for (int k = 0; k < columns; k += 16) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0, b1;
                        wmma::load_matrix_sync(a, s.activated + row * Stride + offset + k, Stride);
                        // Packed [output, padded_input] weights are column-major B.
                        // Load directly to fragments, without a block-wide B stage.
                        wmma::load_matrix_sync(b0, weight + column * columns + k, columns);
                        wmma::load_matrix_sync(b1, weight + (column + 128) * columns + k, columns);
                        wmma::mma_sync(acc0, a, b0, acc0);
                        wmma::mma_sync(acc1, a, b1, acc1);
                    }
                    wmma::store_matrix_sync(s.hidden[0] + row * HiddenStride + column,
                                            acc0, HiddenStride, wmma::mem_row_major);
                    wmma::store_matrix_sync(s.hidden[0] + row * HiddenStride + column + 128,
                                            acc1, HiddenStride, wmma::mem_row_major);
                }
            }
            sync.sync();
            // One pass adds bias, applies ReLU and converts the next input.
            // Scalar heads keep FP32; Tensor Core heads consume rounded FP16.
            for (int e = tid; e < Rows * kWidth; e += Threads) {
                const int row = e / kWidth, col = e % kWidth;
                const float value = relu(s.hidden[0][row * HiddenStride + col] +
                                         p.biases[layer * kWidth + col]);
                if (layer == 7 && !TensorHeads) s.hidden[0][row * HiddenStride + col] = value;
                else s.activated[row * Stride + Padded + col] = __float2half_rn(value);
            }
            sync.sync();
            weight += columns * kWidth;
        }
    }
};
using WmmaTrunk = WmmaTrunkThreads<kThreads>;

// Pad the concatenated 10/13 outputs to one 16-column Tensor Core tile.
// Reuse the now-dead FP32 trunk buffer for the accumulator tile. No extra
// shared memory or kernel launch is needed, including in a named-barrier group.
struct WmmaHeads {
    template <int Rows, int Heads, bool SixDof, int Threads, int FinalBuffer,
              typename Storage, typename SyncPolicy>
    __device__ __forceinline__ static void run(
            const Params& p, Storage& s, int tid, int64_t begin,
            const float*, const SyncPolicy& sync) {
        namespace wmma = nvcuda::wmma;
        constexpr int TrunkHalfWeights = 2 * 96 * kWidth + 7 * kWidth * kWidth;
        const half* weight = static_cast<const half*>(p.half_weights) + TrunkHalfWeights;
        const int warp = tid / 32;
        if (warp < Rows / 16) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll 1
            for (int k = 0; k < kWidth; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                wmma::load_matrix_sync(a, s.activated + warp * 16 * Storage::kActivationStride +
                                      Storage::kPaddedInput + k, Storage::kActivationStride);
                wmma::load_matrix_sync(b, weight + k, kWidth);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(s.hidden[0] + warp * 16 * Storage::kHiddenStride,
                                   acc, Storage::kHiddenStride, wmma::mem_row_major);
        }
        sync.sync();
        for (int job = tid; job < Rows * Heads; job += Threads) {
            const int r = job / Heads, head = job % Heads;
            const int64_t row = begin + r;
            const float value = s.hidden[0][r * Storage::kHiddenStride + head] +
                                p.biases[8 * kWidth + head];
            if (SixDof) s.heads[job] = value;
            if (row < p.rows) {
                if (!SixDof && head < 3) p.dx[row * 3 + head] = value;
                else if (head >= (SixDof ? 6 : 3) && head < (SixDof ? 10 : 7))
                    p.dr[row * 4 + head - (SixDof ? 6 : 3)] = value;
                else if (head >= (SixDof ? 10 : 7))
                    p.ds[row * 3 + head - (SixDof ? 10 : 7)] = value;
            }
        }
    }
};
template <bool TensorHeads>
using WmmaHeadsPolicy = typename std::conditional<TensorHeads, WmmaHeads, ScalarHeads>::type;
}  // namespace d3dgs
