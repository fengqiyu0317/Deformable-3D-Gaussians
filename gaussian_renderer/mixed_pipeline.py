"""Inference-only sequence pipeline for exact Raster + next-frame WMMA deform."""
import torch
from diff_gaussian_rasterization import _C
from gaussian_renderer import render
class MlpMixedInferencePipeline:
    """PE/time prefix runs before each prepared-feature raster/MLP Mixed pair."""
    def __init__(self, gaussians, pipeline, background, fused_deform, physical_blocks=0,
                 schedule='subgroup', deform_threads=128):
        from deform_cuda import PreparedDeformInference
        from mixed_cuda import MixedRasterMlp
        self.gaussians = gaussians
        self.pipeline = pipeline
        self.background = background
        self.deform = fused_deform
        self.prefix = PreparedDeformInference(fused_deform)
        self.mixed = MixedRasterMlp(fused_deform, physical_blocks=physical_blocks,
                                    schedule=schedule, deform_threads=deform_threads)
        self.last_stats = {}

    def render_views(self, cameras):
        if torch.is_grad_enabled():
            raise RuntimeError('MlpMixedInferencePipeline requires no_grad')
        cameras = list(cameras)
        self.last_stats = dict(frames=len(cameras), prefixes=0, fill_mlp=0, mixed_pairs=0, drain_raster=0)
        if not cameras:
            return
        xyz = self.gaussians.get_xyz.detach().contiguous()
        slots = [self.deform.allocate_outputs(len(xyz)), self.deform.allocate_outputs(len(xyz))]
        if not len(xyz):
            for camera in cameras:
                yield render(camera, self.gaussians, self.pipeline, self.background, *slots[0],
                             is_6dof=self.deform.is_6dof)
            return
        features = self.prefix.allocate_features(len(xyz))
        times = [camera.fid.unsqueeze(0).expand(len(xyz), -1) for camera in cameras]
        self.prefix.prepare(xyz, times[0], out=features)
        self.last_stats['prefixes'] += 1
        self.prefix(features, out=slots[0])
        self.last_stats['fill_mlp'] = 1
        for index, camera in enumerate(cameras):
            current, following = index % 2, (index + 1) % 2
            state = render(camera, self.gaussians, self.pipeline, self.background, *slots[current],
                           is_6dof=self.deform.is_6dof, raster_backend='prepare')
            H, W = state['render'].shape[1:]
            if index + 1 < len(cameras):
                self.prefix.prepare(xyz, times[index + 1], out=features)
                self.last_stats['prefixes'] += 1
                self.mixed(state['leaf_inputs'], H, W, state['leaf_outputs'], features, slots[following])
                self.last_stats['mixed_pairs'] += 1
            else:
                ranges, ids, xy, rgb, depths, conic, bg = state['leaf_inputs']
                _C.raster_leaf_out(ranges, ids, W, H, xy, rgb, depths, conic, bg,
                                   *state['leaf_outputs'], 1, xyz.new_empty(0))
                self.last_stats['drain_raster'] += 1
            yield state
