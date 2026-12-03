"""Occlusion mask options and previews shared by the composite demo runners."""

import os
from pathlib import Path


def pix2gestalt_checkpoint():
    path = Path(os.environ.get('PIX2GESTALT_CHECKPOINT', 'checkpoints/epoch=000005.ckpt')).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}; see docs/PIX2GESTALT_INTEGRATION.md')
    return path.resolve()


def add_mask_options(parser):
    parser.add_argument('--filter-points-threshold', type=float, default=1.0,
                        help='Depth continuity threshold for mask previews and generation (default: disabled)')
    parser.add_argument('--backface-culling', action='store_true',
                        help='Cull back-facing object pixels in mask previews and generation')
    parser.add_argument('--outline-fill', action='store_true', help='Mark enclosed gaps in isolated object renders')
    parser.add_argument('--foreground-masking', action='store_true',
                        help='Clear environment coverage behind source depth edges')


def mask_arguments(*, filter_points_threshold=1.0, outline_fill=False, foreground_masking=False,
                   backface_culling=False, sv3d_mask_dir=None):
    arguments = ['--filter_points_threshold', str(filter_points_threshold)]
    if backface_culling:
        arguments.append('--backface-culling')
    if outline_fill:
        arguments.append('--outline_fill')
    if foreground_masking:
        arguments.append('--foreground_masking')
    if sv3d_mask_dir is not None:
        arguments.extend(['--sv3d-mask-dir', str(sv3d_mask_dir)])
    elif not (outline_fill or foreground_masking):
        arguments.extend(['--pix2gestalt_checkpoint', str(pix2gestalt_checkpoint())])
    return arguments


def preview_masks(root, trajectory=None, *, filter_points_threshold=1.0,
                  outline_fill=False, foreground_masking=False, backface_culling=False):
    import numpy as np
    import torch

    from cosmos_predict1.diffusion.inference.composite_occlusion import OutlineFillPredictor, foreground_missing_mask
    from cosmos_predict1.diffusion.inference.composite_review import predict_and_save_occlusion
    from cosmos_predict1.diffusion.inference.composite_scene import SceneSpec, build_composite_scene
    from scripts.composite_examples.camera_path import camera_path, load_camera_path

    scene = SceneSpec.load(root / 'inputs/scene_121.json')
    if trajectory is not None:
        scene.target_w2cs = camera_path(scene.cameras()[0].shape[1], load_camera_path(trajectory))
    device = torch.device('cuda')
    poses, intrinsics = scene.cameras(device)
    composite = build_composite_scene(scene, device=device, filter_points_threshold=filter_points_threshold,
                                      backface_culling=backface_culling)
    directory = root / ('occlusion_preview' if outline_fill or foreground_masking else 'pix2gestalt_preview')
    if backface_culling:
        directory = directory.with_name(f'{directory.name}_culled')
    if outline_fill:
        predict_and_save_occlusion(composite, poses, intrinsics, 0, OutlineFillPredictor(), {}, directory, fps=24)
    elif not foreground_masking:
        from contextlib import closing

        from cosmos_predict1.diffusion.inference.pix2gestalt_predictor import Pix2GestaltPredictor

        with closing(Pix2GestaltPredictor(pix2gestalt_checkpoint(), device=device)) as predictor:
            predict_and_save_occlusion(composite, poses, intrinsics, 0, predictor, {}, directory, fps=24)
    if foreground_masking:
        directory.mkdir(parents=True, exist_ok=True)
        sources = composite.conditioning_source_ids
        slot = sources.index(composite.environment_source_id) if composite.environment_source_id in sources else None
        for start in range(0, poses.shape[1], 8):
            chunk_poses, chunk_intrinsics = poses[:, start:start + 8], intrinsics[:, start:start + 8]
            rendered = composite.render_conditioning(
                chunk_poses, chunk_intrinsics, start_frame_idx=start,
                include_depth=True, include_environment_winner=True)
            missing = foreground_missing_mask(composite, chunk_poses, chunk_intrinsics, rendered, slot)
            np.savez_compressed(directory / f'foreground_{start:06d}.npz', missing=missing.cpu().numpy())
    print(f'Saved occlusion masks to {directory}', flush=True)
