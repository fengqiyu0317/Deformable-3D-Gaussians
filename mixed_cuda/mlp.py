"""One launch: exact raster + next-frame MLP/heads from prepared features."""
import hashlib
import os
from pathlib import Path
import torch

_EXTENSION = None


def _extension():
    global _EXTENSION
    if _EXTENSION is None:
        from torch.utils.cpp_extension import load
        root = Path(__file__).resolve().parent
        repo = root.parent
        sources = [root/'csrc/mlp_binding.cpp', root/'csrc/mlp_forward.cu']
        headers = [root/'csrc/mlp_params.h', root/'csrc/params.h']
        headers += [repo/'deform_cuda/csrc'/f for f in
                    ('device.cuh', 'wmma_device.cuh', 'mlp_device.cuh', 'split_checks.h')]
        headers += [repo/'submodules/depth-diff-gaussian-rasterization/cuda_rasterizer'/f
                    for f in ('raster_leaf.cuh', 'config.h')]
        digest = hashlib.sha256(b''.join(p.read_bytes() for p in sources+headers)).hexdigest()[:12]
        name = 'd3dgs_mixed_exact_mlp_' + digest
        build = None
        if os.environ.get('D3DGS_DEFORM_BUILD_DIR'):
            build = Path(os.environ['D3DGS_DEFORM_BUILD_DIR'])/name
            build.mkdir(parents=True, exist_ok=True)
        _EXTENSION = load(name=name, sources=[str(p) for p in sources],
                          build_directory=str(build) if build else None,
                          extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '--ptxas-options=-v', '-lineinfo'],
                          verbose=os.environ.get('D3DGS_DEFORM_BUILD_VERBOSE') == '1')
    return _EXTENSION


class MixedRasterMlp:
    """Prepared, allocation-free exact raster + MLP/heads; PE/time is external."""
    def __init__(self, fused_deform, physical_blocks=0, schedule='subgroup', deform_threads=256):
        if fused_deform.backend != 'wmma_fp16_tail':
            raise ValueError('MixedRasterMlp requires wmma_fp16_tail')
        if not isinstance(physical_blocks, int) or not 0 <= physical_blocks <= 2**31-1:
            raise ValueError('physical_blocks must be a nonnegative int32')
        if schedule not in ('subgroup', 'cta'):
            raise ValueError('schedule must be subgroup or cta')
        if deform_threads not in (128, 256) or (schedule == 'cta' and deform_threads != 256):
            raise ValueError('Use 128/256 subgroup threads, or 256 CTA threads')
        self.deform = fused_deform
        self.physical_blocks = physical_blocks
        self.schedule = schedule
        self.deform_threads = deform_threads
        self._schedule_id = 0 if schedule == 'subgroup' else 1
        self._backend = _extension()
        self.resource_usage()

    def resource_usage(self):
        d = self.deform
        with torch.cuda.device(d.device):
            values = self._backend.resource_usage(d.is_blender, d.is_6dof, d.tile_rows,
                                                  self._schedule_id, self.deform_threads)
        return dict(zip(('registers_per_thread', 'static_shared_bytes', 'max_threads_per_block',
                         'active_blocks_per_sm', 'local_bytes_per_thread', 'dynamic_shared_bytes',
                         'sm_count', 'threads_per_block'), values))

    def __call__(self, raster_inputs, H, W, raster_out, features, deform_out):
        if torch.is_grad_enabled():
            raise RuntimeError('MixedRasterMlp requires no_grad/inference_mode')
        if len(raster_inputs) != 7 or len(raster_out) != 4 or len(deform_out) != 3:
            raise ValueError('Expected 7 raster inputs, 4 raster outputs, 3 deform outputs')
        d = self.deform
        ranges, ids, xy, rgb, depths, conic, bg = raster_inputs
        self._backend.forward_out(ranges, ids, W, H, xy, rgb, depths, conic, bg, *raster_out,
                                  features, d.weights, d.biases, d.weights_fp16, *deform_out,
                                  d.is_blender, d.is_6dof, d.tile_rows, self.physical_blocks,
                                  self._schedule_id, self.deform_threads)
        return tuple(raster_out), tuple(deform_out)
