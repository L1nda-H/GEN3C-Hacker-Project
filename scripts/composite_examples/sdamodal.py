"""Occlusion mask options and previews shared by the composite demo runners."""

import os
from pathlib import Path


def sdamodal_models():
    checkpoint = Path(os.environ.get('SDAMODAL_CHECKPOINT', 'checkpoints/ckpt_SDAmodal.tar')).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Missing {checkpoint}; see docs/SDAMODAL_INTEGRATION.md')
    dift_model = os.environ.get('SDAMODAL_DIFT_MODEL', 'sd2-community/stable-diffusion-2-1')
    return checkpoint, dift_model


def add_mask_options(parser):
    parser.add_argument('--filter-points-threshold', type=float, default=1.0,
                        help='Depth continuity threshold for mask previews and generation (default: disabled)')
    parser.add_argument('--outline-fill', action='store_true', help='Mark enclosed gaps in isolated object renders')
    parser.add_argument('--foreground-masking', action='store_true',
                        help='Clear environment coverage behind source depth edges')


def sdamodal_arguments(*, filter_points_threshold=1.0, outline_fill=False, foreground_masking=False):
    arguments = ['--filter_points_threshold', str(filter_points_threshold)]
    if outline_fill:
        arguments.append('--outline_fill')
    if foreground_masking:
        arguments.append('--foreground_masking')
    if not (outline_fill or foreground_masking):
        checkpoint, dift_model = sdamodal_models()
        arguments.extend(['--sdamodal_checkpoint', str(checkpoint), '--sdamodal_dift_model', dift_model])
    return arguments


def preview_sdamodal(root, trajectory=None, *, filter_points_threshold=1.0,
                    outline_fill=False, foreground_masking=False):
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
    composite = build_composite_scene(scene, device=device, filter_points_threshold=filter_points_threshold)
    directory = root / ('occlusion_preview' if outline_fill or foreground_masking else 'sdamodal_preview')
    predictor = None
    if outline_fill:
        predictor = OutlineFillPredictor()
    elif not foreground_masking:
        from cosmos_predict1.diffusion.inference.sdamodal_predictor import SDAmodalPredictor

        checkpoint, dift_model = sdamodal_models()
        predictor = SDAmodalPredictor(checkpoint, device=device, dift_model=dift_model)
    if predictor is not None:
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
