#pragma once
#include "wmma_device.cuh"

namespace d3dgs {
constexpr int kFeatureWidth = 96;

// The prefix keeps the existing FP32 PE/time-network arithmetic and rounding
// boundary. It is a separate launch; its FP16 output is immutable during MLP.
template <int Rows, bool Blender, bool SixDof>
struct PrefixScratch {
    static constexpr int kHiddenStride = kWidth + 8;
    float encoded[Rows * (Blender ? 93 : 84)];
    float hidden[1][Rows * kHiddenStride];
};

template <int Rows, bool Blender, bool SixDof>
__device__ __forceinline__ void deform_prefix_device(
        const Params& p, PrefixScratch<Rows, Blender, SixDof>& s,
        half* features, int tid, int64_t begin) {
    constexpr int Input = Blender ? 93 : 84;
    constexpr int Heads = SixDof ? 13 : 10;
    constexpr int TimeInput = Blender ? 13 : 21;
    constexpr int HiddenStride = PrefixScratch<Rows, Blender, SixDof>::kHiddenStride;
    constexpr int TrunkWeights = 2 * Input * kWidth + 7 * kWidth * kWidth;
    constexpr int Threads = kThreads;
    const CtaSync sync{};
    // PE order: raw xyz, then sin(xyz*2^f), cos(xyz*2^f), by frequency.
    for (int e = tid; e < Rows * (63 + TimeInput); e += Threads) {
        const int r = e / (63 + TimeInput), c = e % (63 + TimeInput);
        const int64_t row = begin + r;
        float value;
        if (c < 63) {
            const int axis = c < 3 ? c : (c - 3) % 3;
            const float x = row < p.rows ? p.xyz[row * 3 + axis] : 0.0f;
            if (c < 3) value = x;
            else {
                const int f = (c - 3) / 6;
                const float angle = ldexpf(x, f);
                value = (c - 3) % 6 < 3 ? sinf(angle) : cosf(angle);
            }
        } else {
            const int tcol = c - 63;
            const float time = row < p.rows ? p.time[row * p.time_stride] : 0.0f;
            if (!tcol) value = time;
            else {
                const float angle = ldexpf(time, (tcol - 1) / 2);
                value = (tcol - 1) % 2 == 0 ? sinf(angle) : cosf(angle);
            }
        }
        s.encoded[r * Input + c] = value;
    }
    sync.sync();

    if (Blender) {
        const float* tw0 = p.weights + TrunkWeights + Heads * kWidth;
        const float* tw1 = tw0 + 13 * kWidth;
        const float* tb0 = p.biases + 8 * kWidth + Heads;
        const float* tb1 = tb0 + kWidth;
        const bool uniform_time = p.time_stride == 0;
        for (int channel = tid; channel < kWidth; channel += Threads) {
            float acc[Rows] = {};
            #pragma unroll 1
            for (int k = 0; k < 13; ++k) {
                const float weight = tw0[k * kWidth + channel];
                #pragma unroll
                for (int r = 0; r < Rows; ++r)
                    if (!uniform_time || r == 0)
                        acc[r] = fmaf(s.encoded[r * Input + 63 + k], weight, acc[r]);
            }
            #pragma unroll
            for (int r = 0; r < Rows; ++r)
                if (!uniform_time || r == 0)
                    s.hidden[0][r * HiddenStride + channel] = relu(acc[r] + tb0[channel]);
        }
        sync.sync();
        if (tid < 30) {
            float tail[Rows] = {};
            #pragma unroll 1
            for (int k = 0; k < kWidth; ++k) {
                const float weight = tw1[k * 30 + tid];
                #pragma unroll
                for (int r = 0; r < Rows; ++r)
                    if (!uniform_time || r == 0)
                        tail[r] = fmaf(s.hidden[0][r * HiddenStride + k], weight, tail[r]);
            }
            #pragma unroll
            for (int r = 0; r < Rows; ++r)
                if (!uniform_time || r == 0)
                    s.encoded[r * Input + 63 + tid] = tail[r] + tb1[tid];
        }
        sync.sync();
        if (uniform_time)
            for (int e = tid; e < (Rows - 1) * 30; e += Threads)
                s.encoded[(1 + e / 30) * Input + 63 + e % 30] = s.encoded[63 + e % 30];
        sync.sync();
    }


    for (int e = tid; e < Rows * kFeatureWidth; e += Threads) {
        const int r = e / kFeatureWidth, c = e % kFeatureWidth;
        if (begin + r < p.rows)
            features[(begin + r) * kFeatureWidth + c] = __float2half_rn(
                c < Input ? s.encoded[r * Input + c] : 0.0f);
    }
}

template <int Rows, bool Blender, bool SixDof>
struct MlpScratch {
    static constexpr int kInput = Blender ? 93 : 84;
    static constexpr int kHeads = SixDof ? 13 : 10;
    static constexpr int kPaddedInput = kFeatureWidth;
    static constexpr int kActivationStride = kFeatureWidth + kWidth + 8;
    static constexpr int kHiddenStride = kWidth + 8;
    alignas(32) float hidden[1][Rows * kHiddenStride];
    float heads[Rows * kHeads];
    alignas(32) half activated[Rows * kActivationStride];
};

// v11-style boundary: only the 8-layer trunk, skip and output heads consume
// precomputed features. No xyz/time access, PE or time MLP in this function.
template <int Rows, bool Blender, bool SixDof, int Threads, typename SyncPolicy>
__device__ __forceinline__ void deform_mlp_device(
        const Params& p, const half* features, MlpScratch<Rows, Blender, SixDof>& s,
        int tid, int64_t tile_start, int64_t tile_step, const SyncPolicy& sync) {
    constexpr int Input = Blender ? 93 : 84;
    constexpr int Heads = SixDof ? 13 : 10;
    constexpr int TrunkWeights = 2 * Input * kWidth + 7 * kWidth * kWidth;
    for (int64_t begin = tile_start * Rows; begin < p.rows; begin += tile_step * Rows) {
        for (int e = tid; e < Rows * kFeatureWidth; e += Threads) {
            const int r = e / kFeatureWidth, c = e % kFeatureWidth;
            s.activated[r * s.kActivationStride + c] = begin + r < p.rows
                ? features[(begin + r) * kFeatureWidth + c] : __float2half_rn(0.0f);
        }
        sync.sync();
        WmmaTrunkThreads<Threads, true, true>::template run<Rows, Input>(p, s, tid, sync);
        WmmaHeads::template run<Rows, Heads, SixDof, Threads, 0>(
            p, s, tid, begin, p.weights + TrunkWeights, sync);
        sync.sync();
        if (SixDof && tid < Rows && begin + tid < p.rows)
            write_se3(s.heads + tid * Heads, p.dx + (begin + tid) * 16);
        sync.sync();
    }
}
}  // namespace d3dgs
