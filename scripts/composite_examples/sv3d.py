"""Synthesize, segment, and align SV3D_p views for one object in a 121-frame scene."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image
import torch

from cosmos_predict1.diffusion.inference.composite_review import save_occlusion_previews
from cosmos_predict1.diffusion.inference.composite_scene import SceneSpec, build_composite_scene, load_prepared_source
from cosmos_predict1.diffusion.inference.forward_warp_utils_pytorch import unproject_points
from cosmos_predict1.diffusion.inference.instance_labeling import load_labeled_source
from cosmos_predict1.diffusion.inference.instance_segmentation import file_sha256


_SIZE = 576
_BATCH = 20
_FRAME_COUNT = 121


def camera_centers(w2c):
    return -(w2c[..., :3, :3].swapaxes(-1, -2) @ w2c[..., :3, 3:4])[..., 0]


def view_angles(center, reference, targets, up):
    up = up / np.linalg.norm(up)
    delta = reference - center
    forward = delta - delta.dot(up) * up
    length = np.linalg.norm(forward)
    if length <= 1e-8 * max(np.linalg.norm(delta), 1e-12):
        raise ValueError('The source camera needs a horizontal direction from the object')
    forward /= length
    sideways = np.cross(up, forward)
    offsets = np.vstack((delta, targets - center))
    horizontal = np.hypot(offsets @ forward, offsets @ sideways)
    if np.any(horizontal <= 1e-8 * np.maximum(np.linalg.norm(offsets, axis=-1), 1e-12)):
        raise ValueError('A target camera is directly above, below, or at the object center')
    azimuth = np.degrees(np.arctan2(offsets @ sideways, offsets @ forward))
    elevation = np.degrees(np.arctan2(offsets @ up, horizontal))
    return azimuth[1:], elevation[1:], float(elevation[0])


def make_clips(azimuth, elevation, reference_elevation, direction=1):
    clips = []
    for start in range(1, len(azimuth), _BATCH):
        clip = [
            dict(frame=index, azimuth=float((direction * azimuth[index]) % 360), elevation=float(elevation[index]))
            for index in range(start, start + _BATCH)
        ]
        clip.sort(key=lambda entry: entry['azimuth'])
        clips.append(clip + [dict(frame=None, azimuth=0., elevation=reference_elevation)])
    return clips


def reference_crop(rgb, mask):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    if not w:
        raise ValueError('The selected object has an empty source mask')
    side = int(np.ceil(max(w, h) / 0.75))
    square = np.full((side, side, 3), 255, dtype=np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    patch = square[y0:y0 + h, x0:x0 + w]
    observed = mask[y:y + h, x:x + w]
    patch[observed] = rgb[y:y + h, x:x + w][observed]
    return Image.fromarray(square).resize((_SIZE, _SIZE), Image.Resampling.LANCZOS), side


def object_setup(scene, source_id, instance_id):
    candidates = []
    for source in scene.sources:
        if source_id is not None and source.source_id != source_id:
            continue
        for selected in source.selected_ids:
            if selected > 0 and (instance_id is None or selected == instance_id):
                candidates.append((source, selected))
    if len(candidates) != 1:
        raise ValueError('Select one object with --source-id and --instance-id')
    source, instance = candidates[0]
    prepared = load_prepared_source(source.prepared_path, source.fingerprint)
    labeled = load_labeled_source(source.labels_path, prepared)
    instance = labeled.registry.resolve(instance)
    key, obs = next(iter(prepared.observations.items()))
    mask = labeled.labels[key] == instance
    points = unproject_points(obs.depth[None, None], obs.w2c[None], obs.intrinsics[None],
                              mask=obs.geometry_mask[None])[0]
    # Use exactly the same transform order as composite sample placement.
    transform = np.asarray(source.source_transform) @ np.asarray(source.object_transforms.get(instance, np.eye(4)))
    transform = transform.astype(np.float64)
    xyz = points[mask & obs.geometry_mask].numpy().astype(np.float64)
    if not len(xyz):
        raise ValueError('The selected object has no valid source geometry')
    center = np.median(xyz @ transform[:3, :3].T + transform[:3, 3], axis=0)
    source_center = camera_centers(obs.w2c.numpy())
    reference_center = transform[:3, :3] @ source_center + transform[:3, 3]
    center_source = np.linalg.solve(transform[:3, :3], center - transform[:3, 3])
    depth = float(obs.w2c[2, :3].numpy() @ center_source + obs.w2c[2, 3].item())
    scale = float(np.linalg.norm(transform[:3, 0]))
    rgb = ((obs.rgb.permute(1, 2, 0).numpy() + 1) * 127.5).round().astype(np.uint8)
    reference, side = reference_crop(rgb, mask.numpy())
    # Projected source crop size determines target scale even when the observed mask is sparse.
    world_per_pixel = (side / _SIZE) * depth * scale / np.diag(obs.intrinsics.numpy())[:2]
    return source, instance, reference, reference_center, center, world_per_pixel


def project_alignment(center, up, pose, intrinsic, world_per_pixel):
    camera_point = pose[:3, :3] @ center + pose[:3, 3]
    if camera_point[2] <= 1e-6:
        raise ValueError('The object center is behind the target camera')
    uvw = intrinsic @ camera_point
    pixel = uvw[:2] / uvw[2]
    up_camera = pose[:3, :3] @ up
    projected_up = (intrinsic @ up_camera)[:2] - pixel * up_camera[2]
    norm = np.linalg.norm(projected_up)
    down = -projected_up / norm if norm > 1e-8 else np.array([0., 1.])
    right = np.array([down[1], -down[0]])
    linear = np.column_stack((right, down)) @ np.diag(np.diag(intrinsic)[:2] * world_per_pixel / camera_point[2])
    return pixel, linear


def align_view(rgb, alpha, observed, pixel, linear):
    """Anchor the whole synthesized object using camera scale and a bounded coverage fit."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 127).astype(np.uint8))
    if n == 1:
        return None, observed.copy(), None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (labels == largest).astype(np.uint8)
    x, y, w, h = stats[largest, :4]
    model_center = np.array([x + (w - 1) / 2, y + (h - 1) / 2])
    matrix = np.column_stack((linear, pixel - linear @ model_center))
    size = (observed.shape[1], observed.shape[0])
    projected = cv2.warpAffine(mask, matrix, size, flags=cv2.INTER_NEAREST)
    rows, cols = np.nonzero(observed)
    if len(rows) >= 32:
        # Keep the scale prior. Fitting a tight box to the visible fragments
        # would shrink the missing side out of the final silhouette.
        extent = np.linalg.norm(linear @ np.array([w, h]))
        radius = max(1, min(64, round(0.1 * extent)))
        step = max(1, radius // 2)

        def score(dx, dy):
            yy, xx = rows - dy, cols - dx
            valid = (yy >= 0) & (yy < size[1]) & (xx >= 0) & (xx < size[0])
            overlap = projected[yy[valid], xx[valid]].sum() / len(rows)
            return overlap - 0.1 * (dx**2 + dy**2) / radius**2

        shifts = (-radius, -step, 0, step, radius)
        dx, dy = max(((dx, dy) for dx in shifts for dy in shifts), key=lambda shift: score(*shift))
        matrix[:, 2] += (dx, dy)
        projected = cv2.warpAffine(mask, matrix, size, flags=cv2.INTER_NEAREST)
    rgba = np.dstack((rgb, mask * 255))
    aligned = cv2.warpAffine(rgba, matrix, size, flags=cv2.INTER_LINEAR)
    return aligned, projected.astype(bool) | observed, matrix


def align_scene(scene, source, instance, poses, intrinsics, center, up, world_per_pixel, output, args):
    raw = output / 'raw'
    folder = output / 'aligned'
    folder.mkdir(exist_ok=True)
    completed = output / 'alignment.json'
    completed.unlink(missing_ok=True)
    composite = build_composite_scene(scene, device=args.alignment_device,
                                      backface_culling=args.backface_culling,
                                      filter_points_threshold=args.filter_points_threshold)
    paths = []
    target_poses, target_k = scene.cameras(args.alignment_device)
    for source_id, object_id, start, _, coverage in composite.iter_object_renders(target_poses, target_k):
        if (source_id, object_id) != (source, instance):
            continue
        for index, observed in enumerate(coverage.cpu().numpy().astype(bool), start):
            path = folder / f'{index:06d}_object.npz'
            silhouette = observed
            matrix = None
            if index:
                rgb = np.array(Image.open(raw / f'{index:06d}.png').convert('RGB'))
                alpha = np.array(Image.open(raw / f'{index:06d}_mask.png').convert('L'))
                rgba = None
                try:
                    pixel, linear = project_alignment(center, up, poses[index], intrinsics[index], world_per_pixel)
                except ValueError:
                    # A behind-camera center gives no usable image-plane anchor.
                    pass
                else:
                    rgba, silhouette, matrix = align_view(rgb, alpha, observed, pixel, linear)
                if rgba is None:
                    rgba = np.zeros((*observed.shape, 4), dtype=np.uint8)
                Image.fromarray(rgba).save(path.with_suffix('.png'))
            np.savez_compressed(path, observed=observed, silhouette=silhouette, missing=silhouette & ~observed,
                                affine=np.full((2, 3), np.nan) if matrix is None else matrix)
            paths.append(path)
    if len(paths) != _FRAME_COUNT:
        raise RuntimeError(f'Expected {_FRAME_COUNT} aligned masks, got {len(paths)}')
    save_occlusion_previews(paths, fps=24)
    settings = dict(backface_culling=args.backface_culling, filter_points_threshold=args.filter_points_threshold)
    temporary = completed.with_suffix('.tmp')
    temporary.write_text(json.dumps(settings, indent=2) + '\n')
    temporary.replace(completed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-spec', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--source-id')
    parser.add_argument('--instance-id', type=int)
    parser.add_argument('--up', type=float, nargs=3, default=[0, -1, 0])
    parser.add_argument('--azimuth-direction', type=int, choices=(-1, 1), default=1)
    parser.add_argument('--sv3d-repo', type=Path, default=Path(os.environ.get('SV3D_REPO', 'checkpoints/generative-models')))
    parser.add_argument('--sv3d-python', default=os.environ.get('SV3D_PYTHON', sys.executable))
    parser.add_argument('--checkpoint', type=Path, default=Path(os.environ.get('SV3D_CHECKPOINT', 'checkpoints/sv3d_p.safetensors')))
    parser.add_argument('--seed', type=int, default=23)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--decode-frames', type=int, choices=range(1, 22), default=2, metavar='1-21')
    parser.add_argument('--segment-model', default='u2net')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--alignment-device', default='cpu')
    parser.add_argument('--backface-culling', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--filter-points-threshold', type=float, default=1.0)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--align-only', action='store_true', help='Reuse existing raw RGB and foreground masks')
    args = parser.parse_args(argv)
    if args.steps <= 0 or not 0 < args.filter_points_threshold <= 1:
        parser.error('Steps must be positive and --filter-points-threshold must be in (0, 1]')
    up = np.asarray(args.up, dtype=np.float64)
    if not np.isfinite(up).all() or not np.linalg.norm(up):
        parser.error('--up must be a finite, nonzero vector')
    up /= np.linalg.norm(up)
    scene = SceneSpec.load(args.scene_spec)
    poses, intrinsics = (tensor[0].numpy().astype(np.float64) for tensor in scene.cameras())
    if len(poses) != _FRAME_COUNT:
        parser.error('Use the saved 121-frame scene. Frame 0 uses existing scene evidence.')
    source, instance, reference, ref_camera, center, world_per_pixel = object_setup(
        scene, args.source_id, args.instance_id,
    )
    azimuth, elevation, ref_elevation = view_angles(center, ref_camera, camera_centers(poses), up)
    plan = dict(version=1, scene=scene.to_dict(), source=source.source_id, instance=instance, up=up.tolist(),
                labels_sha256=file_sha256(Path(source.labels_path).with_suffix('.json')),
                center=center.tolist(), source_camera=ref_camera.tolist(),
                steps=args.steps, seed=args.seed, segment_model=args.segment_model,
                checkpoint=str(args.checkpoint.expanduser().resolve()), clips=make_clips(
                    azimuth, elevation, ref_elevation, args.azimuth_direction,
                ))
    output = args.output_dir.resolve()
    path = output / 'plan.json'
    serialized = json.dumps(plan, indent=2, allow_nan=False) + '\n'
    if path.exists() and path.read_text() != serialized:
        raise ValueError('The output directory holds a different SV3D plan. Choose a new --output-dir.')
    output.mkdir(parents=True, exist_ok=True)
    reference.save(output / 'reference.png')
    temporary = path.with_suffix('.tmp')
    temporary.write_text(serialized)
    temporary.replace(path)
    print(f'Planned {len(plan["clips"])} clips for source {source.source_id}, instance {instance}', flush=True)
    if args.plan_only:
        return
    if not args.align_only:
        repo = args.sv3d_repo.expanduser().resolve()
        checkpoint = args.checkpoint.expanduser().resolve()
        for required in (repo / 'scripts/sampling/configs/sv3d_p.yaml', checkpoint):
            if not required.is_file():
                raise FileNotFoundError(f'Missing {required}. See docs/SV3D_COMPOSITE.md.')
        subprocess.run([args.sv3d_python, str(Path(__file__).with_name('sv3d_worker.py').resolve()),
                        str(output), str(repo), str(checkpoint), '--device', args.device,
                        '--decode-frames', str(args.decode_frames)], check=True)
    align_scene(scene, source.source_id, instance, poses, intrinsics, center, up, world_per_pixel, output, args)
    print(f'Saved aligned silhouettes to {output / "aligned"}', flush=True)


if __name__ == '__main__':
    main()
