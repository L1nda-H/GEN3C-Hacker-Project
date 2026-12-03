"""Masks for unknown object coverage in composite conditioning."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from cosmos_predict1.diffusion.inference.instance_segmentation import file_sha256


class OutlineFillPredictor:
    """Fill enclosed gaps in one isolated, target-view object render."""

    radius = 4
    metadata = {'name': 'outline_fill', 'closing_radius_px': radius}

    def predict(self, rgb, observed_coverage):
        observed = observed_coverage.cpu().numpy().astype(np.uint8)
        padding = self.radius + 1
        padded = np.pad(observed, padding)
        size = 2 * self.radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel)
        cv2.floodFill(closed, None, (0, 0), 2)
        silhouette = closed[padding:-padding, padding:-padding] != 2
        return torch.from_numpy(silhouette).to(observed_coverage.device)


class SV3DMaskPredictor:
    """Use cached SV3D silhouettes, including frames without observed pixels."""

    def __init__(self, directory, scene, *, backface_culling, filter_points_threshold):
        directory = Path(directory).resolve()
        plan = json.loads((directory / 'plan.json').read_text())
        alignment = json.loads((directory / 'alignment.json').read_text())
        if plan['scene'] != scene.to_dict():
            raise ValueError('SV3D masks were aligned to a different scene or camera path')
        source = next(entry for entry in scene.sources if entry.source_id == plan['source'])
        if plan['labels_sha256'] != file_sha256(Path(source.labels_path).with_suffix('.json')):
            raise ValueError('SV3D masks were aligned to an older object label revision')
        if alignment != dict(backface_culling=backface_culling, filter_points_threshold=filter_points_threshold):
            raise ValueError('Use the same backface culling and depth filter settings as the SV3D alignment run')
        self.object_key = plan['source'], plan['instance']
        self.directory = directory / 'aligned'
        self.metadata = dict(name='sv3d_p', directory=str(directory), source=plan['source'], instance=plan['instance'])

    def predict_frame(self, source, instance, frame, observed):
        if frame == 0 or (source, instance) != self.object_key:
            return observed
        with np.load(self.directory / f'{frame:06d}_object.npz', allow_pickle=False) as arrays:
            return torch.from_numpy(arrays['silhouette'])


def predict_missing_masks(composite, poses, intrinsics, start, predictor, boundary, review=None):
    """Union missing pixels by frame and retain one frame of predictions for the overlap."""
    frames = poses.shape[1]
    union = torch.zeros((frames, *composite.image_size), dtype=torch.bool, device=poses.device)
    next_boundary = {}
    predict_frame = getattr(predictor, 'predict_frame', None)
    for source, instance, first, rgb, coverage in composite.iter_object_renders(poses, intrinsics, start):
        key = source, instance
        for index, (image, mask) in enumerate(zip(rgb, coverage)):
            frame = first + index
            offset = frame - start
            observed = mask.bool()
            if offset == 0 and key in boundary:
                silhouette = boundary[key].to(device=observed.device)
            elif predict_frame is not None or observed.any():
                prediction = (predictor.predict(image, observed) if predict_frame is None
                              else predict_frame(source, instance, frame, observed))
                if not isinstance(prediction, torch.Tensor) or prediction.shape != observed.shape:
                    raise ValueError("Amodal predictor must return a tensor with target shape [H,W]")
                if prediction.dtype != torch.bool:
                    raise ValueError("Amodal predictor must return a boolean mask")
                silhouette = prediction.to(device=observed.device) | observed
            else:
                silhouette = observed
            missing = silhouette & ~observed
            union[offset] |= missing
            if offset == frames - 1:
                next_boundary[key] = silhouette.cpu()
            if review is not None:
                review(frame, source, instance, observed, silhouette, missing)
    return union, next_boundary


def apply_missing_object_masks(rendered, missing, environment_slot):
    """Mark predicted object gaps as unknown where the environment won visibility."""
    cleared = rendered['environment_winner'] & missing
    if environment_slot is not None:
        rendered['rgb'][0, :, environment_slot].masked_fill_(cleared[:, None], -1.)
        rendered['coverage'][0, :, environment_slot].masked_fill_(cleared[:, None], 0.)
        if 'depth' in rendered:
            rendered['depth'][0, :, environment_slot].masked_fill_(cleared, 0.)
    return cleared


def foreground_missing_mask(composite, poses, intrinsics, rendered, environment_slot):
    """Compare the depth-edge mesh with conditioning owned by environment instance 0."""
    environment = rendered['environment_winner']
    if environment_slot is None or not environment.any():
        return torch.zeros_like(environment)
    depth = rendered['depth'][0, :, environment_slot].masked_fill(~environment, 0)
    return composite.render_foreground_mask(poses, intrinsics, depth)
