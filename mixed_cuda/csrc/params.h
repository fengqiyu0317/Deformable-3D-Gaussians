#pragma once
#include <cuda_runtime_api.h>
#include <vector_types.h>
#include <cstdint>
#include <vector>

namespace d3dgs_mixed {
struct Raster {
    const uint2* ranges;
    const uint32_t* ids;
    const float2* xy;
    const float* rgb;
    const float* depths;
    const float4* conic;
    const float* background;
    float *color, *depth, *T;
    uint32_t* contributors;
    int width, height;
};
struct Deform {
    const float *xyz, *time, *weights, *biases;
    const void* half_weights;
    float *dx, *dr, *ds;
    int64_t rows, time_stride;
    bool tensor_heads;
};
void launch(const Raster&, const Deform&, bool, bool, int, int, int, int, cudaStream_t);
std::vector<int64_t> resources(bool, bool, int, int, int, bool);
}
