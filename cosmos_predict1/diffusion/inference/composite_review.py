"""Writer-rank review artifacts, separate from composite generation."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from cosmos_predict1.diffusion.inference.composite_occlusion import predict_missing_masks
from cosmos_predict1.diffusion.inference.instance_segmentation import file_sha256


def source_manifest(scene, composite):
    """Use already validated label provenance; hash label JSON only on the writer."""
    return [dict(
        source_id=source.source_id, fingerprint=source.fingerprint,
        labels_sha256=file_sha256(Path(source.labels_path).with_suffix('.json')),
        **composite.source_provenance[source.source_id],
        resolved_ids=sorted(composite.selections[source.source_id]),
        source_transform=composite.source_transforms[source.source_id].tolist(),
        object_transforms={str(i): t.tolist() for (owner, i), t in composite.object_transforms.items()
                           if owner == source.source_id},
    ) for source in scene.sources]


def save_manifest(directory, manifest):
    (directory / 'generation.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')


def save_render(directory, start, rendered):
    """Copy review arrays to CPU; do not retain GPU tensors after returning."""
    arrays = {name: value.cpu().numpy() for name, value in rendered.items()}
    np.savez_compressed(directory / f'render_{start:06d}.npz', **arrays)
    for buffer in range(arrays['rgb'].shape[2]):
        suffix = f'{start:06d}_buffer_{buffer:03d}'
        first_rgb = ((arrays['rgb'][0, 0, buffer].transpose(1, 2, 0) + 1) * 127.5).round().astype(np.uint8)
        cv2.imwrite(str(directory / f'rgb_{suffix}.png'), first_rgb[:, :, ::-1])
        cv2.imwrite(str(directory / f'coverage_{suffix}.png'),
                    (arrays['coverage'][0, 0, buffer, 0] * 255).astype(np.uint8))
        z = arrays['depth'][0, 0, buffer]
        cv2.imwrite(str(directory / f'depth_{suffix}.png'),
                    (z / max(float(z.max()), 1e-8) * 65535).round().astype(np.uint16))


def save_seed(directory, seed):
    """Save the composed image-conditioning seed separately from source buffers."""
    array = seed.cpu().numpy()
    np.save(directory / 'seed.npy', array)
    rgb = ((array[0, :, 0].transpose(1, 2, 0) + 1) * 127.5).round().astype(np.uint8)
    cv2.imwrite(str(directory / 'seed.png'), rgb[:, :, ::-1])


def save_seed_result(directory, result):
    save_seed(directory, result.rgb)
    metadata_path = directory / 'seed_metadata.json'
    metadata_path.write_text(json.dumps(result.metadata, indent=2, allow_nan=False) + '\n')
    np.savez_compressed(directory / 'seed_diagnostics.npz', **result.diagnostics)
    for name in ('observed', 'synthesized', 'background_synthesized', 'environment_removal',
                 'uncertainty', 'environment_depth_valid'):
        if name in result.diagnostics:
            cv2.imwrite(str(directory / f'seed_{name}.png'),
                        result.diagnostics[name].astype(np.uint8) * 255)


def save_occlusion_object(directory, frame, source_id, instance_id, observed, silhouette, missing):
    """Save an individual object prediction in target-frame coordinates."""
    source_key = hashlib.sha256(source_id.encode()).hexdigest()
    path = directory / f'{frame:06d}_{source_key}_{instance_id}.npz'
    np.savez_compressed(path, source_id=source_id, instance_id=instance_id,
                        observed=observed.cpu().numpy(), silhouette=silhouette.cpu().numpy(),
                        missing=missing.cpu().numpy())
    return path


def save_occlusion_previews(frame_paths, *, fps):
    """Animate the saved masks for each object in a chunk."""
    objects = {}
    for path in sorted(frame_paths):
        _, object_key = path.stem.split('_', 1)
        objects.setdefault(object_key, []).append(path)

    # Background, observed coverage, and predicted missing pixels.
    palette = [10, 17, 24, 104, 200, 221, 244, 184, 91]
    for object_key, paths in objects.items():
        frames = []
        for path in paths:
            with np.load(path, allow_pickle=False) as masks:
                pixels = masks['observed'].astype(np.uint8)
                pixels[masks['missing']] = 2
            frame = Image.fromarray(pixels)
            frame.putpalette(palette)
            if frame.width > 640:
                height = max(1, round(frame.height * 640 / frame.width))
                frame = frame.resize((640, height), Image.Resampling.NEAREST)
            frames.append(frame)
        # GIF stores centiseconds. Round frame boundaries to keep the playback duration accurate.
        times = [round(index * 100 / fps) for index in range(len(frames) + 1)]
        duration = [10 * (end - start) for start, end in zip(times, times[1:])]
        frames[0].save(paths[0].with_name(f'preview_{object_key}.gif'), save_all=True,
                       append_images=frames[1:], duration=duration, loop=0)


def save_occlusion_review(directory, start, rendered, missing, cleared, *, foreground=None):
    """Save post-suppression conditioning beside the original render."""
    arrays = {} if foreground is None else {'foreground_missing': foreground.cpu().numpy()}
    np.savez_compressed(directory / f'occlusion_{start:06d}.npz',
                        **{name: value.cpu().numpy() for name, value in rendered.items()},
                        **arrays, missing=missing.cpu().numpy(), cleared=cleared.cpu().numpy())


def predict_and_save_occlusion(composite, poses, intrinsics, start, predictor, boundary, directory, *, fps):
    """Predict object silhouettes and write their masks and GIF previews."""
    directory.mkdir(parents=True, exist_ok=True)
    frame_paths = []

    def save_frame(*args):
        frame_paths.append(save_occlusion_object(directory, *args))

    missing, boundary = predict_missing_masks(composite, poses, intrinsics, start, predictor, boundary, save_frame)
    save_occlusion_previews(frame_paths, fps=fps)
    return missing, boundary
