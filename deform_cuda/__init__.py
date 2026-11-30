"""Single-launch inference for the repository's 8 x 256 DeformNetwork.

    fused = FusedDeformInference(deform.deform)
    with torch.no_grad():
        d_xyz, d_rotation, d_scaling = fused(xyz, time_input)

Packing/building happens once. The forward call launches just one CUDA kernel,
including positional encoding, the Blender time MLP, skip and output heads.
The source network is a snapshot: construct a new adapter after changing weights.
"""

import hashlib
import os
from pathlib import Path

import torch

_EXTENSIONS = {}
_BACKENDS = {"scalar": 0, "cutlass_f32": 1, "cutlass_tf32x3": 2, "wmma_fp16": 3, "wmma_fp16_tail": 4}


def _extension(backend="scalar"):
    cutlass_root = os.environ.get("D3DGS_CUTLASS_DIR")
    with_cutlass = backend.startswith("cutlass_")
    key = cutlass_root if with_cutlass else None
    if with_cutlass and not cutlass_root:
        raise RuntimeError("Set D3DGS_CUTLASS_DIR to CUTLASS v3.8.0")
    if key not in _EXTENSIONS:
        from torch.utils.cpp_extension import load

        root = Path(__file__).resolve().parent / "csrc"
        sources = [root / "binding.cpp", root / "forward.cu", root / "wmma_forward.cu"]
        headers = [root / "device.cuh", root / "wmma_device.cuh"]
        includes = []
        defines = []
        if with_cutlass:
            include = Path(cutlass_root).resolve() / "include"
            if not (include / "cutlass" / "cutlass.h").is_file():
                raise RuntimeError(f"CUTLASS headers not found in {include}")
            includes = [str(include)]
            defines = ["-DD3DGS_WITH_CUTLASS=1"]
            sources.append(root / "cutlass_forward.cu")
            headers.append(root / "cutlass_device.cuh")
        digest = hashlib.sha256(b"".join(p.read_bytes() for p in sources + headers)
                                + str(key).encode()).hexdigest()[:12]
        name = "d3dgs_deform_f32_" + digest
        build_root = os.environ.get("D3DGS_DEFORM_BUILD_DIR")
        build = None
        if build_root:
            build = str(Path(build_root) / name)
            Path(build).mkdir(parents=True, exist_ok=True)
        _EXTENSIONS[key] = load(
            name=name,
            sources=[str(p) for p in sources],
            extra_include_paths=includes,
            extra_cflags=["-O3"] + defines,
            extra_cuda_cflags=["-O3", "--ptxas-options=-v", "-lineinfo"] + defines,
            build_directory=build,
            verbose=os.environ.get("D3DGS_DEFORM_BUILD_VERBOSE") == "1",
        )
    return _EXTENSIONS[key]


class FusedDeformInference:
    """Frozen inference adapter, with the same return order as DeformModel.step.

    xyz: contiguous CUDA float32 [N,3].
    time: CUDA float32 scalar, [1], [1,1] or [N,1]; expanded/strided rows work.
    out: optional three contiguous tensors for allocation-free calls/CUDA graphs.
    tile_rows: 4/8/16 for scalar, 16/32/64 for CUTLASS/WMMA; 256 threads per CTA.
    backend: scalar, cutlass_f32 (FP32 SIMT), or cutlass_tf32x3 (3-product
        TF32 Tensor Core GEMM with FP32 storage/accumulation).
        wmma_fp16 uses FP16 trunk weights/inputs with FP32 accumulation/heads.
        wmma_fp16_tail also uses FP16 final activations/head weights and Tensor
        Core FP32 accumulation. Biases, time MLP, SE(3), outputs remain FP32.

    No backward is provided. Calls must be inside no_grad/inference_mode.
    """

    def __init__(self, network, tile_rows=16, backend="scalar"):
        if backend not in _BACKENDS:
            raise ValueError(f"Unknown backend: {backend}; expected {tuple(_BACKENDS)}")
        self.backend = backend
        self._backend_id = _BACKENDS[backend]
        tiles = (4, 8, 16) if backend == "scalar" else (16, 32, 64)
        if tile_rows not in tiles:
            raise ValueError(f"tile_rows must be one of {tiles} for {backend}")
        self.tile_rows = tile_rows
        self.is_blender = bool(network.is_blender)
        self.is_6dof = bool(network.is_6dof)
        encoded = 93 if self.is_blender else 84
        expected = [(256, encoded)] + [(256, 256)] * 4
        expected += [(256, encoded + 256), (256, 256), (256, 256)]
        if network.D != 8 or network.W != 256 or list(network.skips) != [4]:
            raise ValueError("Only D=8, W=256, skips=[4] are supported")
        if len(network.linear) != 8 or [tuple(m.weight.shape) for m in network.linear] != expected:
            raise ValueError("Expected the default positional encoding and trunk shapes")
        if network.t_multires != (6 if self.is_blender else 10):
            raise ValueError("Unsupported time positional encoding")

        heads = ([network.branch_w, network.branch_v] if self.is_6dof
                 else [network.gaussian_warp])
        heads += [network.gaussian_rotation, network.gaussian_scaling]
        expected_heads = [(3, 256), (3, 256), (4, 256), (3, 256)] if self.is_6dof else [
            (3, 256), (4, 256), (3, 256)]
        if [tuple(m.weight.shape) for m in heads] != expected_heads:
            raise ValueError("Unexpected deformation head shapes")
        modules = list(network.linear) + heads
        if self.is_blender:
            if len(network.timenet) != 3 or not isinstance(network.timenet[1], torch.nn.ReLU):
                raise ValueError("Expected Linear/ReLU/Linear time MLP")
            if (tuple(network.timenet[0].weight.shape), tuple(network.timenet[2].weight.shape)) != (
                    (256, 13), (30, 256)):
                raise ValueError("Expected time MLP 13 -> 256 -> 30")
            modules += [network.timenet[0], network.timenet[2]]
        device = network.linear[0].weight.device
        for module in modules:
            for parameter in (module.weight, module.bias):
                if parameter is None or parameter.device != device or not parameter.is_cuda or parameter.dtype != torch.float32:
                    raise ValueError("All weights and biases must be CUDA float32 on one device")
        self.device = device
        if backend == "cutlass_tf32x3" and torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError("cutlass_tf32x3 requires compute capability >= 8.0")
        if backend.startswith("wmma_fp16") and torch.cuda.get_device_capability(device)[0] < 7:
            raise ValueError("wmma_fp16 requires compute capability >= 7.0")

        # [input, output] layout makes the 256 threads' weight loads contiguous.
        # Merge the small output heads only; trunk nonlinearities stay intact.
        with torch.no_grad():
            packed = [m.weight.detach().t().contiguous().reshape(-1) for m in network.linear]
            packed.append(torch.cat([m.weight.detach() for m in heads], 0).t().contiguous().reshape(-1))
            biases = [m.bias.detach() for m in network.linear]
            biases.append(torch.cat([m.bias.detach() for m in heads]))
            if self.is_blender:
                packed += [m.weight.detach().t().contiguous().reshape(-1)
                           for m in (network.timenet[0], network.timenet[2])]
                biases += [network.timenet[0].bias.detach(), network.timenet[2].bias.detach()]
            self.weights = torch.cat(packed).contiguous()
            self.biases = torch.cat(biases).contiguous()
            if backend.startswith("wmma_fp16"):
                half_trunk = []
                for index, module in enumerate(network.linear):
                    weight = module.weight.detach()
                    if index in (0, 5):
                        # Padding belongs between PE and hidden, matching shared A.
                        padded = torch.zeros((256, 96 + (256 if index == 5 else 0)),
                                             device=device, dtype=torch.float32)
                        padded[:, :encoded] = weight[:, :encoded]
                        if index == 5:
                            padded[:, 96:] = weight[:, encoded:]
                        weight = padded
                    half_trunk.append(weight.to(torch.float16).contiguous().reshape(-1))
                if backend == "wmma_fp16_tail":
                    tail = torch.zeros((16, 256), device=device, dtype=torch.float32)
                    tail[:sum(m.weight.shape[0] for m in heads)] = torch.cat(
                        [m.weight.detach() for m in heads], 0)
                    half_trunk.append(tail.to(torch.float16).contiguous().reshape(-1))
                self.weights_fp16 = torch.cat(half_trunk).contiguous()
                if not torch.isfinite(self.weights_fp16).all().item():
                    raise ValueError("WMMA weights must be finite and fit in FP16")
        self._backend = _extension(backend)
        if backend != "scalar":
            self.resource_usage()  # Configure dynamic shared memory before graph capture.

    def allocate_outputs(self, rows):
        xyz_shape = (rows, 4, 4) if self.is_6dof else (rows, 3)
        return tuple(torch.empty(shape, device=self.device, dtype=torch.float32) for shape in (
            xyz_shape, (rows, 4), (rows, 3)))

    def __call__(self, xyz, time, out=None):
        if torch.is_grad_enabled():
            raise RuntimeError("FusedDeformInference requires torch.no_grad() or torch.inference_mode()")
        if out is None:
            out = self.allocate_outputs(xyz.shape[0])
        if len(out) != 3:
            raise ValueError("out must contain (d_xyz, d_rotation, d_scaling)")
        if self.backend.startswith("wmma_fp16"):
            forward = (self._backend.forward_wmma_tail_out if self.backend == "wmma_fp16_tail"
                       else self._backend.forward_wmma_out)
            forward(xyz, time, self.weights, self.biases,
                                           self.weights_fp16, *out, self.is_blender,
                                           self.is_6dof, self.tile_rows)
        else:
            self._backend.forward_out(xyz, time, self.weights, self.biases, *out,
                                      self.is_blender, self.is_6dof, self.tile_rows, self._backend_id)
        return tuple(out)

    def resource_usage(self):
        with torch.cuda.device(self.device):
            values = self._backend.resource_usage(self.is_blender, self.is_6dof, self.tile_rows, self._backend_id)
        return dict(zip(("registers_per_thread", "static_shared_bytes", "max_threads_per_block",
                         "active_blocks_per_sm", "local_bytes_per_thread", "dynamic_shared_bytes"), values))


from .split import PreparedDeformInference

__all__ = ["FusedDeformInference", "PreparedDeformInference"]
