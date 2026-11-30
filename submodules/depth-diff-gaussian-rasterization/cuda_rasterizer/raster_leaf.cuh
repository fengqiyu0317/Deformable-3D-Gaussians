/* Derived from the local 4DGaussians v11 Raster adapter, itself derived from
 * Graphdeco forward.cu. The original research LICENSE.md applies. */
#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include "config.h"
namespace CudaRasterizer { namespace Leaf {
constexpr int kThreads = BLOCK_X * BLOCK_Y;
struct Scratch {
    float2 xy[kThreads];
    float4 conic[kThreads];
    float4 rgb_depth[kThreads];
};
struct CtaSync {
    __device__ unsigned count(bool done) const { return __syncthreads_count(done); }
    __device__ void sync() const { __syncthreads(); }
};
// Exactly the Raster subgroup participates. Partners must use a distinct ID.
struct SubgroupSync {
    int barrier_id;
    __device__ unsigned count(bool done) const {
        unsigned result, value = done ? 1u : 0u;
        asm volatile("{ .reg .pred p; setp.ne.u32 p, %3, 0; bar.red.popc.u32 %0, %1, %2, p; }"
                     : "=r"(result) : "r"(barrier_id), "r"(kThreads), "r"(value) : "memory");
        return result;
    }
    __device__ void sync() const {
        asm volatile("bar.sync %0, %1;" : : "r"(barrier_id), "r"(kThreads) : "memory");
    }
};
template <uint32_t CHANNELS, bool FAST_MATH, typename Sync>
__device__ __forceinline__ void render_leaf_device(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W,
	int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float* __restrict__ depths,
	const float4* __restrict__ conic_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	float* __restrict__ out_depth,
	int logical_grid_x,
	int logical_grid_y,
	int ptb_start_block_pos,
	int ptb_iter_block_step,
	int ptb_end_block_pos,
	int local_thread,
	Scratch& scratch, Sync sync)
{
	static_assert(CHANNELS == 3,
		"the Raster-optimized mixed adapter requires RGB features");
	constexpr int kRenderThreads = BLOCK_X * BLOCK_Y;
	// exp(-5.55) is safely below 1/255.  The opacity guard keeps this
	// early-out conservative even if a caller supplies a nonstandard value.
	constexpr float kConservativePowerCutoff = -5.55f;
	if (local_thread < 0 || local_thread >= kRenderThreads)
		return;

	auto& collected_xy = scratch.xy;
	auto& collected_conic_opacity = scratch.conic;
	auto& collected_rgb_depth = scratch.rgb_depth;

	const int logical_grid_size = logical_grid_x * logical_grid_y;
	const int logical_end = min(ptb_end_block_pos, logical_grid_size);
	for (int block_pos = ptb_start_block_pos;
		 block_pos < logical_end;
		 block_pos += ptb_iter_block_step)
	{
		const int logical_block_x = block_pos % logical_grid_x;
		const int logical_block_y = block_pos / logical_grid_x;
		const int logical_thread_x = local_thread % BLOCK_X;
		const int logical_thread_y = local_thread / BLOCK_X;

		const uint2 pix_min = {
			static_cast<uint32_t>(logical_block_x * BLOCK_X),
			static_cast<uint32_t>(logical_block_y * BLOCK_Y)};
		const uint2 pix = {
			pix_min.x + static_cast<uint32_t>(logical_thread_x),
			pix_min.y + static_cast<uint32_t>(logical_thread_y)};
		const uint32_t pix_id = static_cast<uint32_t>(W) * pix.y + pix.x;
		const float2 pixf = {static_cast<float>(pix.x), static_cast<float>(pix.y)};

		const bool inside = pix.x < static_cast<uint32_t>(W) &&
			pix.y < static_cast<uint32_t>(H);
		bool done = !inside;
		const uint2 range = ranges[block_pos];
		const int range_size = static_cast<int>(range.y - range.x);
		const int rounds = (range_size + kRenderThreads - 1) / kRenderThreads;
		int to_do = range_size;

		float transmittance = 1.0f;
		uint32_t last_contributor = 0;
		float color[CHANNELS] = {0};
		float depth = 0.0f;

		for (int round = 0; round < rounds; ++round, to_do -= kRenderThreads)
		{
			const unsigned int num_done = sync.count(done);
			if (num_done == kRenderThreads)
				break;

			const int progress = round * kRenderThreads + local_thread;
			if (progress < range_size)
			{
				const int gaussian_id = point_list[range.x + progress];
				const int feature_offset = gaussian_id * CHANNELS;
				collected_xy[local_thread] = points_xy_image[gaussian_id];
				collected_conic_opacity[local_thread] = conic_opacity[gaussian_id];
				collected_rgb_depth[local_thread] = make_float4(
					features[feature_offset],
					features[feature_offset + 1],
					features[feature_offset + 2],
					depths[gaussian_id]);
			}
			sync.sync();

			const int batch_size = min(kRenderThreads, to_do);
			for (int j = 0; !done && j < batch_size; ++j)
			{
				// Start both independent geometry loads before consuming either.
				// In the old order delta immediately depended on xy, then the
				// quadratic immediately depended on a later conic load, producing
				// two serial short-scoreboard windows.
				const float4 conic = collected_conic_opacity[j];
				const float2 xy = collected_xy[j];
				const float2 delta = {xy.x - pixf.x, xy.y - pixf.y};
				float power;
				if (FAST_MATH)
				{
					const float dx2 = delta.x * delta.x;
					const float dy2 = delta.y * delta.y;
					const float quadratic = fmaf(
						conic.x, dx2, conic.z * dy2);
					power = fmaf(
						-conic.y, delta.x * delta.y, -0.5f * quadratic);
				}
				else
				{
					power = -0.5f *
						(conic.x * delta.x * delta.x +
						 conic.z * delta.y * delta.y) -
						conic.y * delta.x * delta.y;
				}
				if (power > 0.0f)
					continue;
				if (conic.w <= 1.0f && power < kConservativePowerCutoff)
					continue;

				const float falloff = FAST_MATH ? __expf(power) : exp(power);
				const float alpha = min(0.99f, conic.w * falloff);
				if (alpha < 1.0f / 255.0f)
					continue;
				const float next_transmittance = FAST_MATH
					? fmaf(-alpha, transmittance, transmittance)
					: transmittance * (1.0f - alpha);
				if (next_transmittance < 0.0001f)
				{
					done = true;
					continue;
				}

				const float4 rgb_depth = collected_rgb_depth[j];
				if (FAST_MATH)
				{
					const float weight = alpha * transmittance;
					color[0] = fmaf(rgb_depth.x, weight, color[0]);
					color[1] = fmaf(rgb_depth.y, weight, color[1]);
					color[2] = fmaf(rgb_depth.z, weight, color[2]);
					depth = fmaf(rgb_depth.w, weight, depth);
				}
				else
				{
					color[0] += rgb_depth.x * alpha * transmittance;
					color[1] += rgb_depth.y * alpha * transmittance;
					color[2] += rgb_depth.z * alpha * transmittance;
					depth += rgb_depth.w * alpha * transmittance;
				}
				transmittance = next_transmittance;
				last_contributor = static_cast<uint32_t>(
					round * kRenderThreads + j + 1);
			}
		}

		if (inside)
		{
			final_T[pix_id] = transmittance;
			n_contrib[pix_id] = last_contributor;
			for (int channel = 0; channel < CHANNELS; ++channel)
				out_color[channel * H * W + pix_id] =
					color[channel] + transmittance * bg_color[channel];
			out_depth[pix_id] = depth;
		}

		sync.sync();
	}
}

} } // CudaRasterizer::Leaf
