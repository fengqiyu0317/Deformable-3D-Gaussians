"""v11-style boundary: PE/time prefix, then prepared-feature MLP and heads."""
import hashlib
import os
from pathlib import Path
import torch

_EXTENSION = None


def _extension():
    global _EXTENSION
    if _EXTENSION is None:
        from torch.utils.cpp_extension import load
        root = Path(__file__).resolve().parent / 'csrc'
        sources = [root/'split_binding.cpp', root/'split_forward.cu']
        headers = [root/f for f in ('device.cuh', 'wmma_device.cuh', 'mlp_device.cuh', 'split_checks.h')]
        digest = hashlib.sha256(b''.join(p.read_bytes() for p in sources+headers)).hexdigest()[:12]
        name = 'd3dgs_deform_split_' + digest
        build = None
        if os.environ.get('D3DGS_DEFORM_BUILD_DIR'):
            build = Path(os.environ['D3DGS_DEFORM_BUILD_DIR'])/name
            build.mkdir(parents=True, exist_ok=True)
        _EXTENSION = load(name=name, sources=[str(p) for p in sources],
                          build_directory=str(build) if build else None,
                          extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '--ptxas-options=-v', '-lineinfo'],
                          verbose=os.environ.get('D3DGS_DEFORM_BUILD_VERBOSE') == '1')
    return _EXTENSION


class PreparedDeformInference:
    """Share a frozen wmma_fp16_tail snapshot; prepare once per frame.

    prepare(xyz, time) -> contiguous FP16 [N,96]. PE and time MLP use FP32,
    then round once to the same half inputs consumed by the full kernel.
    __call__(features) executes only trunk/skip/heads (and optional SE3 epilogue).
    Both stages accept caller-owned buffers and use the current CUDA stream.
    """
    def __init__(self, fused_deform, threads=256):
        if fused_deform.backend != 'wmma_fp16_tail':
            raise ValueError('Prepared deform requires wmma_fp16_tail')
        if threads not in (128, 256):
            raise ValueError('MLP threads must be 128 or 256')
        self.deform = fused_deform
        self.threads = threads
        self._backend = _extension()
        self.resource_usage()

    def allocate_features(self, rows):
        return torch.empty((rows, 96), device=self.deform.device, dtype=torch.float16)

    def allocate_outputs(self, rows):
        return self.deform.allocate_outputs(rows)

    def prepare(self, xyz, time, out=None):
        if torch.is_grad_enabled():
            raise RuntimeError('PreparedDeformInference requires no_grad/inference_mode')
        if out is None:
            out = self.allocate_features(xyz.shape[0])
        d = self.deform
        self._backend.prefix_out(xyz, time, d.weights, d.biases, out, d.is_blender, d.is_6dof)
        return out

    def __call__(self, features, out=None):
        if torch.is_grad_enabled():
            raise RuntimeError('PreparedDeformInference requires no_grad/inference_mode')
        if out is None:
            out = self.allocate_outputs(features.shape[0])
        if len(out) != 3:
            raise ValueError('Expected three output tensors')
        d = self.deform
        self._backend.mlp_out(features, d.weights, d.biases, d.weights_fp16, *out,
                              d.is_blender, d.is_6dof, d.tile_rows, self.threads)
        return tuple(out)

    def resource_usage(self):
        d = self.deform
        with torch.cuda.device(d.device):
            values = self._backend.resource_usage(d.is_blender, d.is_6dof, d.tile_rows, self.threads)
        return dict(zip(('registers_per_thread', 'static_shared_bytes', 'max_threads_per_block',
                         'active_blocks_per_sm', 'local_bytes_per_thread', 'dynamic_shared_bytes'), values))
