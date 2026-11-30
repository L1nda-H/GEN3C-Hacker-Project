"""Load and interpolate absolute numeric OpenCV world-to-camera poses.

The only trajectory format is {"version": 1, "poses": [{"time": ..., "w2c": ...}]}.
Sampling depends solely on these numbers, with no source geometry or scene scale.
"""
import json
import math
from pathlib import Path

import torch

from cosmos_predict1.diffusion.inference.camera_validation import validate_opencv_cameras


def validate_camera_path(settings):
    if not isinstance(settings, dict) or set(settings) != {'version', 'poses'}:
        raise ValueError('Camera path requires only version and poses; movement specifications are not supported')
    if type(settings['version']) is not int or settings['version'] != 1:
        raise ValueError('Camera path requires version 1')
    keys = settings['poses']
    if not isinstance(keys, list) or not keys:
        raise ValueError('poses requires at least one timed w2c matrix')
    previous = -1.
    for key in keys:
        if not isinstance(key, dict) or set(key) != {'time', 'w2c'}:
            raise ValueError('Each pose requires only time and w2c')
        t = key['time']
        if type(t) not in (int, float) or not math.isfinite(t) or not previous < t <= 1 or t < 0:
            raise ValueError('Pose times must increase strictly within [0,1]')
        previous = t
        matrix = key['w2c']
        if (not isinstance(matrix, list) or len(matrix) != 4
                or any(not isinstance(row, list) or len(row) != 4 for row in matrix)
                or any(type(v) not in (int, float) for row in matrix for v in row)):
            raise ValueError('w2c must be a numeric 4x4 matrix')
    if keys[0]['time'] != 0 or (len(keys) > 1 and keys[-1]['time'] != 1):
        raise ValueError('Poses must span time 0 to 1, or have one constant pose at 0')
    try:
        poses = torch.tensor([key['w2c'] for key in keys], dtype=torch.float64)
        validate_opencv_cameras(poses, torch.eye(3, dtype=torch.float64).repeat(len(poses), 1, 1))
    except (ValueError, TypeError, RuntimeError, OverflowError) as error:
        raise ValueError('Poses require finite rigid OpenCV world-to-camera 4x4 matrices') from error
    return settings


def load_camera_path(path):
    """Read and validate a poses-only trajectory JSON file."""
    return validate_camera_path(json.loads(Path(path).read_text()))


def _intervals(keys, progress):
    if len(keys) == 1:
        return torch.zeros(len(progress), dtype=torch.long), torch.zeros_like(progress)
    times = torch.tensor([k['time'] for k in keys], dtype=torch.float64)
    index = (torch.searchsorted(times, progress, right=True) - 1).clamp(0, len(keys) - 2)
    u = (progress - times[index]) / (times[index + 1] - times[index])
    return index, u


def _matrix_quaternion(rotation):
    """Stable matrix-to-unit-quaternion conversion, order [w,x,y,z]."""
    trace = rotation.trace()
    candidates = torch.stack((1+trace, 1+2*rotation[0, 0]-trace,
                              1+2*rotation[1, 1]-trace, 1+2*rotation[2, 2]-trace)).clamp_min(0).sqrt()
    w, x, y, z = candidates
    r = rotation
    rows = torch.stack((
        torch.stack((w*w, r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1])),
        torch.stack((r[2, 1]-r[1, 2], x*x, r[1, 0]+r[0, 1], r[0, 2]+r[2, 0])),
        torch.stack((r[0, 2]-r[2, 0], r[1, 0]+r[0, 1], y*y, r[2, 1]+r[1, 2])),
        torch.stack((r[1, 0]-r[0, 1], r[0, 2]+r[2, 0], r[2, 1]+r[1, 2], z*z)),
    ))
    index = candidates.argmax()
    return rows[index] / (2 * candidates[index])


def _pose_track(keys, progress):
    c2ws = torch.linalg.inv(torch.tensor([k['w2c'] for k in keys], dtype=torch.float64))
    index, u = _intervals(keys, progress)
    following = (index + 1).clamp_max(len(keys) - 1)
    centers = c2ws[index, :3, 3] * (1-u[:, None]) + c2ws[following, :3, 3] * u[:, None]
    quaternions = torch.stack([_matrix_quaternion(r) for r in c2ws[:, :3, :3]])
    a, b = quaternions[index], quaternions[following]
    dot = (a*b).sum(-1)
    b = torch.where((dot < 0)[:, None], -b, b)
    dot = dot.abs().clamp(0, 1)
    angle = dot.acos()
    denominator = angle.sin().clamp_min(1e-12)
    spherical = (a * (((1-u)*angle).sin()/denominator)[:, None]
                 + b * ((u*angle).sin()/denominator)[:, None])
    q = torch.where((dot > .9995)[:, None], a*(1-u[:, None]) + b*u[:, None], spherical)
    q = torch.nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    rotation = torch.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), -1).reshape(-1, 3, 3).transpose(-1, -2)
    return centers, rotation


def camera_path(num_frames, settings):
    """Sample timed poses: linear camera centers and shortest-arc rotation SLERP."""
    validate_camera_path(settings)
    if type(num_frames) is not int or num_frames < 1:
        raise ValueError('Camera path requires a positive integer frame count')
    progress = torch.linspace(0, 1, num_frames, dtype=torch.float64)
    keys = settings['poses']
    centers, rotation = _pose_track(keys, progress)
    poses = torch.eye(4, dtype=torch.float64).repeat(1, num_frames, 1, 1)
    poses[0, :, :3, :3] = rotation
    poses[0, :, :3, 3] = -(rotation @ centers[..., None]).squeeze(-1)
    # Retain authored matrices exactly at matching times, including endpoints.
    times = torch.tensor([key['time'] for key in keys], dtype=torch.float64)
    upper = torch.searchsorted(times, progress).clamp_max(len(keys) - 1)
    lower = (upper - 1).clamp_min(0)
    nearest = torch.where((progress-times[upper]).abs() <= (progress-times[lower]).abs(), upper, lower)
    exact = (progress-times[nearest]).abs() <= 1e-12
    authored = torch.tensor([key['w2c'] for key in keys], dtype=torch.float64)
    poses[0, exact] = authored[nearest[exact]]
    poses = poses.float()
    validate_opencv_cameras(poses, torch.eye(3).repeat(1, num_frames, 1, 1))
    return poses
