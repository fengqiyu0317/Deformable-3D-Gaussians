// Inference-only adapters for the optimized Raster leaf. Original training ABI is retained.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cstdint>
#include "rasterize_points.h"
#include "cuda_rasterizer/rasterizer_impl.h"
#include "cuda_rasterizer/forward.h"
#include "cuda_rasterizer/config.h"
std::function<char*(size_t)> resizeFunctional(torch::Tensor&);
static std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
rasterize_inference(
	const torch::Tensor& background,
	const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx, 
	const float tan_fovy,
    const int image_height,
    const int image_width,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const bool prefiltered,
	const bool debug, const int backend, bool prepare_only)
{
  TORCH_CHECK(!at::GradMode::is_enabled(), "Raster leaf is inference-only; use torch.no_grad()");
  TORCH_CHECK(backend >= 0 && backend <= 2, "Unknown Raster leaf backend");
  TORCH_CHECK(means3D.is_cuda() && means3D.scalar_type() == torch::kFloat32,
              "means3D must be CUDA float32");
  TORCH_CHECK(image_width > 0 && image_height > 0 &&
      int64_t(image_width) * image_height < INT_MAX, "Invalid image dimensions");
  for (const auto& t : {background, colors, opacity, scales, rotations, cov3D_precomp,
                       viewmatrix, projmatrix, sh, campos}) {
      if (t.numel()) TORCH_CHECK(t.is_cuda() && t.device() == means3D.device() &&
          t.scalar_type() == torch::kFloat32, "Raster inputs must be float32 on the same CUDA device");
  }
  TORCH_CHECK(background.numel() == 3 && viewmatrix.numel() == 16 && projmatrix.numel() == 16 &&
              campos.numel() == 3, "Invalid Raster camera/background shape");
  c10::cuda::CUDAGuard device_guard(means3D.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
    AT_ERROR("means3D must have dimensions (num_points, 3)");
  }
  
  TORCH_CHECK(means3D.size(0) < INT_MAX, "Too many Gaussians");
  const int P = means3D.size(0);
  TORCH_CHECK(opacity.numel() == P, "Expected one opacity per Gaussian");
  TORCH_CHECK(colors.numel() == 0 || colors.numel() == int64_t(P) * 3, "Invalid RGB shape");
  TORCH_CHECK((colors.numel() != 0) != (sh.numel() != 0) || P == 0,
              "Supply exactly one of RGB/SH");
  TORCH_CHECK(degree >= 0 && degree <= 3, "Supported SH degrees are 0..3");
  if (sh.numel()) TORCH_CHECK(sh.dim() == 3 && sh.size(0) == P && sh.size(2) == 3 &&
      sh.size(1) >= (degree + 1) * (degree + 1), "Invalid SH shape");
  if (!cov3D_precomp.numel()) {
      TORCH_CHECK(scales.numel() == int64_t(P) * 3 &&
          rotations.numel() == int64_t(P) * 4, "Invalid scale/rotation shape");
  } else {
      TORCH_CHECK(cov3D_precomp.numel() == int64_t(P) * 6, "Invalid covariance shape");
  }
  const int H = image_height;
  const int W = image_width;

  auto int_opts = means3D.options().dtype(torch::kInt32);
  auto float_opts = means3D.options().dtype(torch::kFloat32);

  torch::Tensor out_color = torch::full({NUM_CHANNELS, H, W}, 0.0, float_opts);
  torch::Tensor out_depth = torch::full({1, H, W}, 0.0, float_opts);
  torch::Tensor radii = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));
  
  const auto device = means3D.device();
  auto options = means3D.options().dtype(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);
  
  int rendered = 0;
  if(P != 0)
  {
	  int M = 0;
	  if(sh.size(0) != 0)
	  {
		M = sh.size(1);
      }

	  rendered = CudaRasterizer::Rasterizer::forward(
	    geomFunc,
		binningFunc,
		imgFunc,
	    P, degree, M,
		background.contiguous().data<float>(),
		W, H,
		means3D.contiguous().data<float>(),
		sh.contiguous().data_ptr<float>(),
		colors.contiguous().data<float>(), 
		opacity.contiguous().data<float>(), 
		scales.contiguous().data_ptr<float>(),
		scale_modifier,
		rotations.contiguous().data_ptr<float>(),
		cov3D_precomp.contiguous().data<float>(), 
		viewmatrix.contiguous().data<float>(), 
		projmatrix.contiguous().data<float>(),
		campos.contiguous().data<float>(),
		tan_fovx,
		tan_fovy,
		prefiltered,
		out_color.contiguous().data<float>(),
		out_depth.contiguous().data<float>(),
		radii.contiguous().data<int>(),
		debug, backend, stream, prepare_only);
  }
  return std::make_tuple(rendered, out_color, out_depth, radii, geomBuffer, binningBuffer, imgBuffer);
}

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansInferenceCUDA(
	const torch::Tensor& background,
	const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx, 
	const float tan_fovy,
    const int image_height,
    const int image_width,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const bool prefiltered,
	const bool debug, const int backend)
{
    return rasterize_inference(background, means3D, colors, opacity, scales, rotations, scale_modifier, cov3D_precomp, viewmatrix, projmatrix, tan_fovx, tan_fovy, image_height, image_width, sh, degree, campos, prefiltered, debug, backend, false);
}

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansPrepareCUDA(
	const torch::Tensor& background,
	const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx, 
	const float tan_fovy,
    const int image_height,
    const int image_width,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const bool prefiltered,
	const bool debug)
{
    return rasterize_inference(background, means3D, colors, opacity, scales, rotations, scale_modifier, cov3D_precomp, viewmatrix, projmatrix, tan_fovx, tan_fovy, image_height, image_width, sh, degree, campos, prefiltered, debug, 1, true);
}

std::vector<torch::Tensor> RasterLeafPreparedViewsCUDA(int P, int R, int H, int W,
    torch::Tensor geometry, torch::Tensor binning, torch::Tensor image, torch::Tensor colors)
{
    TORCH_CHECK(!at::GradMode::is_enabled(), "Prepared Raster is inference-only");
    TORCH_CHECK(P > 0 && R >= 0 && H > 0 && W > 0 && int64_t(H) * W < INT_MAX,
                "Invalid prepared Raster dimensions");
    for (const auto& t : {geometry, binning, image})
        TORCH_CHECK(t.is_cuda() && t.device() == geometry.device() && t.is_contiguous() &&
                    t.scalar_type() == torch::kUInt8 && t.dim() == 1, "Expected CUDA byte buffers");
    c10::cuda::CUDAGuard guard(geometry.device());
    TORCH_CHECK(geometry.numel() >= CudaRasterizer::required<CudaRasterizer::GeometryState>(P) &&
                binning.numel() >= CudaRasterizer::required<CudaRasterizer::BinningState>(R) &&
                image.numel() >= CudaRasterizer::required<CudaRasterizer::ImageState>(int64_t(H) * W),
                "Truncated prepared Raster buffer");
    char* g = reinterpret_cast<char*>(geometry.data_ptr());
    char* b = reinterpret_cast<char*>(binning.data_ptr());
    char* i = reinterpret_cast<char*>(image.data_ptr());
    auto geom = CudaRasterizer::GeometryState::fromChunk(g, P);
    auto bins = CudaRasterizer::BinningState::fromChunk(b, R);
    auto img = CudaRasterizer::ImageState::fromChunk(i, int64_t(H) * W);
    // The deleter holds the owning tensor alive; these are views, not copies.
    auto view = [](void* ptr, std::vector<int64_t> shape, torch::ScalarType dtype, torch::Tensor owner) {
        return torch::from_blob(ptr, shape, [owner](void*) {}, owner.options().dtype(dtype));
    };
    const int tiles = ((W + 15) / 16) * ((H + 15) / 16);
    torch::Tensor rgb;
    if (colors.numel()) {
        TORCH_CHECK(colors.is_cuda() && colors.device() == geometry.device() &&
                    colors.scalar_type() == torch::kFloat32 && colors.is_contiguous() &&
                    colors.numel() == int64_t(P) * 3, "Invalid precomputed RGB");
        rgb = colors.view({P, 3});
    } else rgb = view(geom.rgb, {P, 3}, torch::kFloat32, geometry);
    return {view(img.ranges, {tiles, 2}, torch::kInt32, image),
            view(bins.point_list, {R}, torch::kInt32, binning),
            view(geom.means2D, {P, 2}, torch::kFloat32, geometry), rgb,
            view(geom.depths, {P}, torch::kFloat32, geometry),
            view(geom.conic_opacity, {P, 4}, torch::kFloat32, geometry),
            view(img.accum_alpha, {H, W}, torch::kFloat32, image),
            view(img.n_contrib, {H, W}, torch::kInt32, image)};
}

void RasterLeafOutCUDA(torch::Tensor ranges, torch::Tensor point_list, int W, int H,
    torch::Tensor xy, torch::Tensor rgb, torch::Tensor depths, torch::Tensor conic,
    torch::Tensor background, torch::Tensor out_color, torch::Tensor out_depth,
    torch::Tensor final_T, torch::Tensor n_contrib, int backend, torch::Tensor partner)
{
    TORCH_CHECK(!at::GradMode::is_enabled(), "Raster leaf is inference-only");
    TORCH_CHECK(backend >= 0 && backend <= 2, "Unknown Raster leaf backend");
    TORCH_CHECK(H > 0 && W > 0 && int64_t(H) * W < INT_MAX, "Invalid image dimensions");
    TORCH_CHECK(ranges.is_cuda(), "Expected CUDA Raster inputs");
    const auto device = ranges.device();
    auto check = [device](const torch::Tensor& t, torch::ScalarType dtype) {
        TORCH_CHECK(t.is_cuda() && t.device() == device && t.scalar_type() == dtype &&
                    t.is_contiguous(), "Raster leaf tensors must be contiguous with matching dtype/device");
    };
    for (const auto& t : {ranges, point_list, n_contrib}) check(t, torch::kInt32);
    for (const auto& t : {xy, rgb, depths, conic, background, out_color, out_depth, final_T})
        check(t, torch::kFloat32);
    const int64_t tiles = int64_t((W + 15) / 16) * ((H + 15) / 16);
    TORCH_CHECK(ranges.dim() == 2 && ranges.size(0) == tiles && ranges.size(1) == 2 &&
                point_list.dim() == 1 && xy.dim() == 2 && xy.size(1) == 2,
                "Invalid prepared Raster shape");
    const int64_t P = xy.size(0);
    TORCH_CHECK(rgb.dim() == 2 && rgb.size(0) == P && rgb.size(1) == 3 &&
                depths.dim() == 1 && depths.numel() == P && conic.dim() == 2 &&
                conic.size(0) == P && conic.size(1) == 4 && background.numel() == 3,
                "Invalid Gaussian/background shape");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(ranges.data_ptr()) % alignof(uint2) == 0 &&
                reinterpret_cast<uintptr_t>(xy.data_ptr()) % alignof(float2) == 0 &&
                reinterpret_cast<uintptr_t>(conic.data_ptr()) % alignof(float4) == 0,
                "Prepared vector loads require aligned ranges/xy/conic tensors");
    TORCH_CHECK(out_color.dim() == 3 && out_color.size(0) == 3 &&
                out_color.size(1) == H && out_color.size(2) == W &&
                out_depth.numel() == int64_t(H) * W && final_T.numel() == int64_t(H) * W &&
                n_contrib.numel() == int64_t(H) * W, "Invalid output shape");
    std::vector<torch::Tensor> inputs{ranges, point_list, xy, rgb, depths, conic, background};
    std::vector<torch::Tensor> outputs{out_color, out_depth, final_T, n_contrib};
    if (partner.numel()) {
        check(partner, torch::kFloat32);
        TORCH_CHECK(backend != 0 && partner.numel() == tiles * 256,
                    "Subgroup probe requires exact/fast leaf and one partner row per tile");
        outputs.push_back(partner);
    }
    auto overlap = [](const torch::Tensor& a, const torch::Tensor& b) {
        const uintptr_t start_a = reinterpret_cast<uintptr_t>(a.data_ptr());
        const uintptr_t start_b = reinterpret_cast<uintptr_t>(b.data_ptr());
        return a.numel() && b.numel() && start_a < start_b + b.numel() * b.element_size() &&
               start_b < start_a + a.numel() * a.element_size();
    };
    for (size_t a = 0; a < outputs.size(); ++a) {
        for (const auto& input : inputs) TORCH_CHECK(!overlap(outputs[a], input), "Output aliases Raster input");
        for (size_t b = 0; b < a; ++b) TORCH_CHECK(!overlap(outputs[a], outputs[b]), "Raster outputs overlap");
    }
    // Values of ranges/IDs come from the trusted prepare stage; the out path
    // performs no D2H validation or allocation and is CUDA-Graph capture safe.
    c10::cuda::CUDAGuard guard(device);
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto range_ptr = reinterpret_cast<const uint2*>(ranges.data_ptr());
    const auto ids = reinterpret_cast<const uint32_t*>(point_list.data_ptr());
    const auto coords = reinterpret_cast<const float2*>(xy.data_ptr());
    const auto conics = reinterpret_cast<const float4*>(conic.data_ptr());
    auto contributors = reinterpret_cast<uint32_t*>(n_contrib.data_ptr());
    if (partner.numel()) FORWARD::renderSubgroup(
        range_ptr, ids, W, H, coords, rgb.data_ptr<float>(), depths.data_ptr<float>(), conics,
        final_T.data_ptr<float>(), contributors, background.data_ptr<float>(),
        out_color.data_ptr<float>(), out_depth.data_ptr<float>(), partner.data_ptr<float>(), backend == 2, stream);
    else FORWARD::render(dim3((W + 15) / 16, (H + 15) / 16), dim3(16, 16),
        range_ptr, ids, W, H, coords, rgb.data_ptr<float>(), depths.data_ptr<float>(), conics,
        final_T.data_ptr<float>(), contributors, background.data_ptr<float>(),
        out_color.data_ptr<float>(), out_depth.data_ptr<float>(), backend, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::map<std::string, int> RasterLeafResourcesCUDA(int backend) {
    return FORWARD::leafResources(backend);
}
