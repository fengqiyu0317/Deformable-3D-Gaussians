# Deformable-3D-Gaussians · MLP-only Mixed

Inference for D8/W256 Deformable-3D-Gaussians checkpoints. The renderer computes position and time features first. Each mixed CUDA block then assigns 256 threads to exact rasterization of the current frame and 128 threads to the next frame's MLP and output heads. This corresponds to the fusion boundary of 4DGaussians v11. The entry point fixes the measured subgroup configuration: 32 Gaussian rows per tile, automatic grid size, FP16 WMMA operands and FP32 accumulation.

## Build and render

Use Linux with CUDA-enabled PyTorch, a matching CUDA toolkit with nvcc, a C++ compiler, setuptools, wheel and Ninja. The reference environment is Jetson AGX Orin (SM 8.7), CUDA 12.6 and PyTorch 2.8. Use a PyTorch build appropriate for the device.

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install --no-build-isolation --no-deps ./submodules/depth-diff-gaussian-rasterization
python3 render_mixed.py --model /path/to/hellwarrior_checkpoint \
  --data /path/to/hellwarrior --iteration 40000 --frames 3 --output renders/example
```

The example expects an upstream-format dataset with test cameras, plus `cfg_args`, `point_cloud/iteration_40000/point_cloud.ply` and `deform/iteration_40000/deform.pth` in the checkpoint directory. The renderer compiles its WMMA extensions on the first run. Set `TORCH_EXTENSIONS_DIR` to select a writable build cache and `MAX_JOBS` to limit compilation concurrency. Omit `--frames` to render the full test split. Each camera produces one RGB PNG in a new output directory. A three-frame run executes two mixed pairs between the first-frame fill and final-frame drain.

## Code and attribution

- [Render entry](render_mixed.py), [cross-frame pipeline](gaussian_renderer/mixed_pipeline.py), [mixed CUDA kernel](mixed_cuda/csrc/mlp_forward.cu), [MLP device code](deform_cuda/csrc/mlp_device.cuh).
- Derived from Ziyi Yang et al., *Deformable 3D Gaussians for High-Fidelity Monocular Dynamic Scene Reconstruction*. [Upstream project at ac42372](https://github.com/ingra14m/Deformable-3D-Gaussians/tree/ac423728df780ee57a82025a6d7c4c7312fdf9bb) · [MIT license](LICENSE).
- The modified differentiable rasterizer and Graphdeco-derived sources carry Inria's Gaussian-Splatting research and evaluation terms. Bundled GLM headers retain their license. [Rasterizer upstream](https://github.com/ingra14m/diff-gaussian-rasterization-extentions/tree/d595eacabe86334988cd4273e0aaa07858b5ad2e) · [Gaussian-Splatting license](submodules/depth-diff-gaussian-rasterization/LICENSE.md) · [GLM license](submodules/depth-diff-gaussian-rasterization/third_party/glm/copying.txt).
