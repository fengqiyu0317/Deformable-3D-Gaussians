"""Render a test-camera sequence with the published mixed kernel."""
import argparse
import ast
from pathlib import Path


def checkpoint_options(model):
    expression = ast.parse((model / "cfg_args").read_text(), mode="eval").body
    if not isinstance(expression, ast.Call) or not isinstance(expression.func, ast.Name) or expression.func.id != "Namespace" or expression.args:
        raise ValueError("Expected cfg_args to contain Namespace(key=value, ...)")
    return {kw.arg: ast.literal_eval(kw.value) for kw in expression.keywords}


def render_options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Checkpoint directory containing cfg_args")
    parser.add_argument("--data", type=Path, required=True, help="Prepared scene directory")
    parser.add_argument("--iteration", type=int, default=-1, help="Checkpoint iteration (-1 selects the latest point cloud)")
    parser.add_argument("--frames", type=int, help="Number of test frames, default all")
    parser.add_argument("--output", type=Path, required=True, help="A new directory for RGB PNGs")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.iteration != -1 and args.iteration < 1:
        parser.error("--iteration must be positive or -1")
    return args


def write_frames(results, directory):
    from PIL import Image
    directory.mkdir(parents=True, exist_ok=False)
    for index, result in enumerate(results):
        pixels = result["render"].detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(pixels).save(directory / f"{index:05d}.png")


def main():
    options = render_options()
    import torch
    from arguments import ModelParams, PipelineParams
    from deform_cuda import FusedDeformInference
    from gaussian_renderer.mixed_pipeline import MlpMixedInferencePipeline
    from scene import GaussianModel, Scene
    from utils.time_utils import DeformNetwork

    parser = argparse.ArgumentParser(add_help=False)
    model, pipe = ModelParams(parser), PipelineParams(parser)
    parser.set_defaults(**checkpoint_options(options.model))
    args = parser.parse_args([])
    args.source_path, args.model_path, args.eval = str(options.data.resolve()), str(options.model.resolve()), True
    dataset = model.extract(args)
    with torch.no_grad():
        gs = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gs, load_iteration=options.iteration, shuffle=False)
        network = DeformNetwork(is_blender=dataset.is_blender, is_6dof=dataset.is_6dof).cuda().eval()
        weights = options.model / "deform" / f"iteration_{scene.loaded_iter}" / "deform.pth"
        network.load_state_dict(torch.load(weights, map_location="cuda", weights_only=True))
        fused = FusedDeformInference(network, backend="wmma_fp16_tail", tile_rows=32)
        bg = torch.full((3,), float(dataset.white_background), dtype=torch.float32, device="cuda")
        mixed = MlpMixedInferencePipeline(gs, pipe.extract(args), bg, fused, physical_blocks=0,
                                          schedule="subgroup", deform_threads=128)
        views = scene.getTestCameras()[:options.frames]
        if not views:
            raise ValueError("No test cameras found")
        if dataset.load2gpu_on_the_fly:
            for view in views:
                view.load2device()
        print("MLP-only Mixed, exact Raster, 256+128 threads, 32 rows/tile")
        write_frames(mixed.render_views(views), options.output)
        print(mixed.last_stats)


if __name__ == "__main__":
    main()
