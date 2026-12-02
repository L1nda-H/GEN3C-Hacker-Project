"""SDAmodal setup and mask previews shared by the composite demo runners."""

import os
from pathlib import Path


def sdamodal_models():
    checkpoint = Path(os.environ.get('SDAMODAL_CHECKPOINT', 'checkpoints/ckpt_SDAmodal.tar')).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Missing {checkpoint}; see docs/SDAMODAL_INTEGRATION.md')
    dift_model = os.environ.get('SDAMODAL_DIFT_MODEL', 'sd2-community/stable-diffusion-2-1')
    return checkpoint, dift_model


def sdamodal_arguments(*, filter_points_threshold=1.0):
    checkpoint, dift_model = sdamodal_models()
    return [
        '--sdamodal_checkpoint', str(checkpoint),
        '--sdamodal_dift_model', dift_model,
        '--filter_points_threshold', str(filter_points_threshold),
    ]


def preview_sdamodal(root, trajectory=None, *, filter_points_threshold=1.0):
    import torch

    from cosmos_predict1.diffusion.inference.composite_review import predict_and_save_occlusion
    from cosmos_predict1.diffusion.inference.composite_scene import SceneSpec, build_composite_scene
    from cosmos_predict1.diffusion.inference.sdamodal_predictor import SDAmodalPredictor
    from scripts.composite_examples.camera_path import camera_path, load_camera_path

    scene = SceneSpec.load(root / 'inputs/scene_121.json')
    if trajectory is not None:
        scene.target_w2cs = camera_path(scene.cameras()[0].shape[1], load_camera_path(trajectory))
    device = torch.device('cuda')
    poses, intrinsics = scene.cameras(device)
    composite = build_composite_scene(scene, device=device, filter_points_threshold=filter_points_threshold)
    checkpoint, dift_model = sdamodal_models()
    predictor = SDAmodalPredictor(checkpoint, device=device, dift_model=dift_model)
    directory = root / 'sdamodal_preview'
    predict_and_save_occlusion(composite, poses, intrinsics, 0, predictor, {}, directory, fps=24)
    print(f'Saved SDAmodal masks and GIF previews to {directory}', flush=True)
