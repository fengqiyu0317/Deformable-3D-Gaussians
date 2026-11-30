#pragma once
#include "params.h"

namespace d3dgs_mlp_mixed {
using Raster = d3dgs_mixed::Raster;
struct Deform {
    const void* features;
    const float *weights, *biases;
    const void* half_weights;
    float *dx, *dr, *ds;
    int64_t rows;
};
void launch(const Raster&, const Deform&, bool, bool, int, int, int, int, cudaStream_t);
std::vector<int64_t> resources(bool, bool, int, int, int);
}
