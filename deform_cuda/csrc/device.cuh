#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

// No PyTorch dependencies. A mixed kernel can reuse this function by supplying
// local threads, its own scratch region and a subgroup SyncPolicy. The default
// remains 256; a WMMA mixed caller may explicitly supply 128.
namespace d3dgs {
constexpr int kWidth = 256;
constexpr int kThreads = 256;

struct Params {
    const float *xyz, *time, *weights, *biases;
    float *dx, *dr, *ds;
    int64_t rows, time_stride;
    const void* half_weights = nullptr;
};

template <int Rows, bool Blender, bool SixDof>
struct Scratch {
    static constexpr int kHiddenStride = kWidth;
    static constexpr int kInput = Blender ? 93 : 84;
    static constexpr int kHeads = SixDof ? 13 : 10;
    float encoded[Rows * kInput];
    float hidden[2][Rows * kWidth];
    float heads[Rows * kHeads];
};

struct CtaSync {
    __device__ __forceinline__ void sync() const { __syncthreads(); }
};

__device__ __forceinline__ float relu(float value) {
    // Preserve NaNs, unlike fmaxf(value, 0).
    return value < 0.0f ? 0.0f : value;
}

// Register micro-tile: four output channels x Rows/4 Gaussian rows per thread.
// Adjacent threads load adjacent channels. Each shared input value feeds four
// FMAs, instead of loading it separately for every output channel.
template <int Rows, int Stride, int Columns>
__device__ __forceinline__ void accumulate(const float* input, const float* weight,
                                          int tid, float (&acc)[Rows]) {
    constexpr int Channels = 4;
    constexpr int ColumnThreads = kWidth / Channels;
    constexpr int RowTile = Rows / Channels;
    const int col = tid % ColumnThreads;
    const int row = (tid / ColumnThreads) * RowTile;
    #pragma unroll 1
    for (int k = 0; k < Columns; ++k) {
        float w[Channels];
        #pragma unroll
        for (int c = 0; c < Channels; ++c)
            w[c] = __ldg(weight + k * kWidth + col + c * ColumnThreads);
        #pragma unroll
        for (int r = 0; r < RowTile; ++r) {
            const float x = input[(row + r) * Stride + k];
            #pragma unroll
            for (int c = 0; c < Channels; ++c)
                acc[r * Channels + c] = fmaf(x, w[c], acc[r * Channels + c]);
        }
    }
}

__device__ __forceinline__ void write_se3(const float* head, float* out) {
    const float theta = sqrtf(head[0] * head[0] + head[1] * head[1] + head[2] * head[2]);
    // Match utils/time_utils.py literally, including its +1e-5 after division.
    // theta=0 retains the reference's undefined/NaN rotation and translation.
    const float x = head[0] / theta + 1e-5f;
    const float y = head[1] / theta + 1e-5f;
    const float z = head[2] / theta + 1e-5f;
    const float v[3] = {head[3] / theta + 1e-5f, head[4] / theta + 1e-5f,
                        head[5] / theta + 1e-5f};
    const float w[9] = {0.f, -z, y, z, 0.f, -x, -y, x, 0.f};
    const float st = sinf(theta), ct = 1.0f - cosf(theta);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        float translation = 0.0f;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            float ww = 0.0f;
            #pragma unroll
            for (int k = 0; k < 3; ++k) ww += w[i * 3 + k] * w[k * 3 + j];
            const float identity = i == j ? 1.0f : 0.0f;
            out[i * 4 + j] = identity + st * w[i * 3 + j] + ct * ww;
            translation += (theta * identity + ct * w[i * 3 + j] + (theta - st) * ww) * v[j];
        }
        out[i * 4 + 3] = translation;
    }
    out[12] = out[13] = out[14] = 0.0f;
    out[15] = 1.0f;
}

struct ScalarTrunk {
    static constexpr int kFinalBuffer = 1;
    template <int Rows, int Input, typename Storage, typename SyncPolicy>
    __device__ __forceinline__ static void run(const Params& p, Storage& s, int tid,
                                             const SyncPolicy& sync) {
        const float* weight = p.weights;
        #pragma unroll 1
        for (int layer = 0; layer < 8; ++layer) {
            float acc[Rows] = {};
            if (layer == 0 || layer == 5) {
                accumulate<Rows, Input, Input>(s.encoded, weight, tid, acc);
                weight += Input * kWidth;
            }
            if (layer != 0) {
                accumulate<Rows, kWidth, kWidth>(s.hidden[(layer - 1) & 1], weight, tid, acc);
                weight += kWidth * kWidth;
            }
            constexpr int Channels = 4, ColumnThreads = kWidth / Channels, RowTile = Rows / Channels;
            const int col = tid % ColumnThreads, row = (tid / ColumnThreads) * RowTile;
            float bias[Channels];
            #pragma unroll
            for (int c = 0; c < Channels; ++c)
                bias[c] = p.biases[layer * kWidth + col + c * ColumnThreads];
            #pragma unroll
            for (int r = 0; r < RowTile; ++r) {
                #pragma unroll
                for (int c = 0; c < Channels; ++c)
                    s.hidden[layer & 1][(row + r) * kWidth + col + c * ColumnThreads] =
                        relu(acc[r * Channels + c] + bias[c]);
            }
            sync.sync();
        }
    }
};

struct ScalarHeads {
    template <int Rows, int Heads, bool SixDof, int Threads, int FinalBuffer,
              typename Storage, typename SyncPolicy>
    __device__ __forceinline__ static void run(
            const Params& p, Storage& s, int tid, int64_t begin,
            const float* weight, const SyncPolicy& sync) {
        for (int job = tid; job < Rows * Heads; job += Threads) {
            const int r = job / Heads, head = job % Heads;
            const int64_t row = begin + r;
            float value = 0.0f;
            #pragma unroll 1
            for (int k = 0; k < kWidth; ++k)
                value = fmaf(s.hidden[FinalBuffer][r * Storage::kHiddenStride + k],
                             weight[k * Heads + head], value);
            value += p.biases[8 * kWidth + head];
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

template <int Rows, bool Blender, bool SixDof, typename SyncPolicy,
          typename Trunk = ScalarTrunk, typename Storage = Scratch<Rows, Blender, SixDof>,
          int Threads = kThreads, typename HeadsPolicy = ScalarHeads>
__device__ __forceinline__ void deform_forward_device(
        const Params& p, Storage& s, int tid,
        int64_t tile_start, int64_t tile_step, const SyncPolicy& sync) {
    constexpr int Input = Scratch<Rows, Blender, SixDof>::kInput;
    constexpr int Heads = Scratch<Rows, Blender, SixDof>::kHeads;
    constexpr int TimeInput = Blender ? 13 : 21;
    constexpr int HiddenStride = Storage::kHiddenStride;
    constexpr int TrunkWeights = 2 * Input * kWidth + 7 * kWidth * kWidth;
    for (int64_t begin = tile_start * Rows; begin < p.rows; begin += tile_step * Rows) {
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

        Trunk::template run<Rows, Input>(p, s, tid, sync);
        const float* weight = p.weights + TrunkWeights;

        // Combined affine heads, no extra ReLU. The public order is xyz, rot, scale.
        HeadsPolicy::template run<Rows, Heads, SixDof, Threads, Trunk::kFinalBuffer>(
            p, s, tid, begin, weight, sync);
        sync.sync();
        if (SixDof && tid < Rows && begin + tid < p.rows)
            write_se3(s.heads + tid * Heads, p.dx + (begin + tid) * 16);
        // Allows persistent/mixed callers to reuse scratch for the next tile.
        sync.sync();
    }
}
}  // namespace d3dgs
