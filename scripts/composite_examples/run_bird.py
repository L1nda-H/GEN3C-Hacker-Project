#!/usr/bin/env python3
"""Preview or generate a push-in and orbit around a prepared bird composite."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.composite_examples.occlusion import add_mask_options, preview_masks, mask_arguments


def bird_camera_path(first_pose, bird_points):
    """Move toward the bird, then arc around it in the seed camera's frame."""
    import torch
    from torch.nn.functional import normalize

    target = (bird_points @ first_pose[:3, :3].T + first_pose[:3, 3]).median(dim=0).values
    if target[2] <= 0:
        raise ValueError("The selected bird must be in front of the seed camera")

    times = torch.linspace(0, 1, 121, dtype=target.dtype)

    def ease(progress):
        progress = progress.clamp(0, 1)
        return progress.square() * (3 - 2 * progress)

    approach = ease(times / 0.55)
    angle = math.radians(14) * ease((times - 0.55) / 0.45)
    offset = (0.28 * approach[:, None] - 1) * target
    x, y, z = offset.unbind(-1)
    center = target + torch.stack((x * angle.cos() - z * angle.sin(), y,
                                   x * angle.sin() + z * angle.cos()), dim=-1)

    # Ease from the seed orientation into a look-at, with the original camera down axis.
    seed_forward = target.new_tensor([0., 0., 1.])
    forward = normalize(torch.lerp(seed_forward, normalize(target - center, dim=-1), approach[:, None]), dim=-1)
    down = target.new_tensor([0., 1., 0.]).expand_as(forward)
    right = normalize(torch.linalg.cross(down, forward), dim=-1)
    rotation = torch.stack((right, torch.linalg.cross(forward, right), forward), dim=1)
    local_w2c = torch.eye(4, dtype=target.dtype).repeat(len(times), 1, 1)
    local_w2c[:, :3, :3] = rotation
    local_w2c[:, :3, 3] = -(rotation @ center[..., None]).squeeze(-1)
    w2cs = local_w2c @ first_pose
    w2cs[0] = first_pose
    return {"version": 1, "poses": [
        {"time": index / 120, "w2c": pose.tolist()} for index, pose in enumerate(w2cs)
    ]}


def prepare(scene_path, root, trajectory):
    import torch
    from cosmos_predict1.diffusion.inference.composite_scene import SceneSpec, build_composite_scene
    from scripts.composite_examples.camera_path import camera_path, load_camera_path
    from scripts.evaluate_real_cache_mvp import export_previews

    with torch.inference_mode():
        scene = SceneSpec.load(scene_path)
        poses, intrinsics = scene.cameras()
        cache = build_composite_scene(scene, device="cpu")
        if trajectory is None:
            if "object" not in cache.sources:
                raise ValueError("The prepared scene needs the bird source named 'object'")
            samples = list(cache._iter_render_inputs(include_rgb=False, source_ids=["object"]))
            if not samples:
                raise ValueError("The prepared scene has no selected bird geometry")
            settings = bird_camera_path(poses[0, 0], torch.cat([sample.points for sample in samples]))
        else:
            settings = load_camera_path(trajectory)

        preview_poses = camera_path(24, settings)
        if not torch.allclose(preview_poses[0, 0], poses[0, 0]):
            raise ValueError("The first camera pose must match the prepared scene's seed camera")
        preview_intrinsics = intrinsics[:, :1].repeat(1, 24, 1, 1)
        preview_scene = replace(scene, target_w2cs=preview_poses, target_intrinsics=preview_intrinsics)

        h, w = scene.image_size
        generation_intrinsics = intrinsics[:, :1].repeat(1, 121, 1, 1)
        for row, ratio in ((0, 1280 / w), (1, 704 / h)):
            generation_intrinsics[..., row, :] *= ratio
            generation_intrinsics[..., row, 2] += (ratio - 1) / 2
        full_scene = replace(scene, target_w2cs=camera_path(121, settings),
                             target_intrinsics=generation_intrinsics, image_size=(704, 1280))

        inputs = root / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        (inputs / "camera_path.json").write_text(json.dumps(settings, indent=2) + "\n")
        preview_scene.save(inputs / "scene.json")
        full_scene.save(inputs / "scene_121.json")
        export_previews(cache, preview_poses, preview_intrinsics, inputs)


def generate(root, *, filter_points_threshold=1.0, outline_fill=False, foreground_masking=False,
             backface_culling=False):
    if os.environ.get("CONDA_PREFIX"):
        os.environ.setdefault("CUDA_HOME", os.environ["CONDA_PREFIX"])
    subprocess.run([
        sys.executable, "-m", "cosmos_predict1.diffusion.inference.gen3c_composite",
        "--scene_spec", str(root / "inputs/scene_121.json"),
        "--checkpoint_dir", os.environ.get("CHECKPOINT_DIR", "checkpoints"),
        *mask_arguments(filter_points_threshold=filter_points_threshold, outline_fill=outline_fill,
                           foreground_masking=foreground_masking, backface_culling=backface_culling),
        "--prompt", "A red-winged blackbird among pink magnolia blossoms. The camera moves closer "
                    "and arcs around the bird, with blurred foreground petals partially obscuring it.",
        "--num_video_frames", "121", "--height", "704", "--width", "1280", "--fps", "24",
        "--guidance", os.environ.get("GUIDANCE", "1"), "--seed", os.environ.get("SEED", "1"),
        "--num_steps", os.environ.get("NUM_STEPS", "35"),
        "--offload_diffusion_transformer", "--offload_tokenizer", "--offload_text_encoder_model",
        "--offload_guardrail_models", "--disable_guardrail",
        "--video_save_folder", str(root), "--video_save_name", "bird",
    ], cwd=REPO_ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Save scenes and CPU previews (default)")
    mode.add_argument("--pix2gestalt-only", "--mask-only", action="store_true", help="Preview masks on the 121-frame scene")
    mode.add_argument("--generate-only", action="store_true", help="Generate a video from the prepared 121-frame scene")
    parser.add_argument("--scene-spec", type=Path, default=REPO_ROOT / "outputs/bird_in_flowers/scene.json",
                        help="Scene JSON from evaluate_real_cache_mvp")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/bird_in_flowers/orbit",
                        help="Directory for the orbit scenes and previews")
    parser.add_argument("--camera-path", type=Path, help="Optional numeric camera path to use during preparation")
    add_mask_options(parser)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    root = args.output_dir.resolve()
    mask_options = dict(filter_points_threshold=args.filter_points_threshold, outline_fill=args.outline_fill,
                        foreground_masking=args.foreground_masking, backface_culling=args.backface_culling)
    scene_ready = (root / "inputs/scene_121.json").is_file()
    if args.generate_only:
        if args.camera_path is not None:
            parser.error("Apply --camera-path with --prepare-only before generation")
        if not scene_ready:
            parser.error("Run with --prepare-only first")
        generate(root, **mask_options)
        return
    if args.pix2gestalt_only:
        import torch

        if not torch.cuda.is_available():
            parser.error("--mask-only requires CUDA")
        mask_arguments(**mask_options)
        if not scene_ready or args.camera_path is not None:
            prepare(args.scene_spec, root, args.camera_path)
        preview_masks(root, **mask_options)
        return
    prepare(args.scene_spec, root, args.camera_path)


if __name__ == "__main__":
    main()
