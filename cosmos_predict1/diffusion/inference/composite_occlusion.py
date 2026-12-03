"""Masks for unknown object coverage in composite conditioning."""

from itertools import groupby, islice

import cv2
import numpy as np
import torch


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


def predict_missing_masks(composite, poses, intrinsics, start, predictor, boundary, review=None):
    """Union missing pixels by frame and retain one frame of predictions for the overlap."""
    frames = poses.shape[1]
    union = torch.zeros((frames, *composite.image_size), dtype=torch.bool, device=poses.device)
    next_boundary = {}
    renders = composite.iter_object_renders(poses, intrinsics, start)
    batch_predict = getattr(predictor, 'predict_sequence', None)
    for key, object_renders in groupby(renders, key=lambda render: render[:2]):
        inputs = ((first + index, image, mask.bool()) for _, _, first, rgb, coverage in object_renders
                  for index, (image, mask) in enumerate(zip(rgb, coverage)))
        if batch_predict is not None:
            predictions = _predict_sequence(batch_predict, predictor.sequence_length, inputs)
        else:
            predictions = _predict_frames(predictor.predict, inputs, start if key in boundary else None)
        for frame, observed, prediction in predictions:
            offset = frame - start
            if offset == 0 and key in boundary:
                silhouette = boundary[key].to(device=observed.device)
            elif prediction is not None or observed.any():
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
                review(frame, *key, observed, silhouette, missing)
    return union, next_boundary


def _predict_frames(predict, inputs, overlap):
    for frame, image, observed in inputs:
        prediction = predict(image, observed) if frame != overlap and observed.any() else None
        yield frame, observed, prediction


def _predict_sequence(predict, length, inputs):
    while clip := list(islice(inputs, length)):
        frame_indices, rgb, coverage = zip(*clip)
        silhouettes = predict(rgb, coverage)
        if not isinstance(silhouettes, torch.Tensor) or silhouettes.shape != (len(clip), *coverage[0].shape):
            raise ValueError("Video amodal predictor must return a tensor with target shape [T,H,W]")
        yield from zip(frame_indices, coverage, silhouettes)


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
