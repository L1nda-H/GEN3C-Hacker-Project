#!/usr/bin/env python3
"""Run the duck composite preparation and GEN3C generation pipeline."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.composite_examples.occlusion import add_mask_options, preview_masks, mask_arguments


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, message):
        self.stream.write(message)
        self.log.write(message)
        return len(message)

    def flush(self):
        self.stream.flush()
        self.log.flush()


@contextmanager
def log_output(path):
    with path.open('w') as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            yield


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true', help='Prepare sources and CPU previews')
    mode.add_argument('--generate-only', action='store_true', help='Generate from an already prepared scene')
    mode.add_argument('--pix2gestalt-only', '--mask-only', action='store_true', help='Save masks without GEN3C generation')
    parser.add_argument('--output-dir', type=Path, default=os.environ.get('OUTPUT_DIR'),
                        help='Output directory; defaults to a new timestamped directory')
    parser.add_argument('--camera-path', type=Path, help='Timed w2c poses JSON; defaults to trajectories/duck.json')
    add_mask_options(parser)
    parser.add_argument('--sv3d-mask-dir', type=Path, help='Use aligned SV3D masks with --generate-only')
    args = parser.parse_args()
    if args.sv3d_mask_dir is not None and (not args.generate_only or args.outline_fill):
        parser.error('--sv3d-mask-dir requires --generate-only and cannot be combined with --outline-fill')
    return args


def preflight(args, *, needs_preparation):
    if not args.prepare_only:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for mask previews and GEN3C; use --prepare-only on CPU')
        mask_arguments(outline_fill=args.outline_fill, foreground_masking=args.foreground_masking,
                       sv3d_mask_dir=args.sv3d_mask_dir)
    if not (args.prepare_only or args.pix2gestalt_only):
        checkpoint = Path(os.environ.get('CHECKPOINT_DIR', 'checkpoints')) / 'Gen3C-Cosmos-7B/model.pt'
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Missing {checkpoint}; see docs/GCP_COMPOSITE_INFERENCE.md')
        import megatron.core
        import transformer_engine.pytorch
    if needs_preparation:
        for batch in ['batch_0000', 'batch_0001']:
            for name in ('rgb.mp4', 'depth.npz', 'mask.npz', 'camera.npz'):
                path = Path('datasets/gen3c_examples') / batch / name
                if not path.is_file() or not path.stat().st_size:
                    raise FileNotFoundError(path)
        if not Path('checkpoints/sam2.1_hiera_tiny.pt').is_file():
            raise FileNotFoundError('Missing checkpoints/sam2.1_hiera_tiny.pt; see docs/REAL_CACHE_MVP_EVALUATION.md')


EXAMPLE = 'duck'
PROMPT = 'A giant yellow rubber duck floating on the ocean surface in a seaside town harbor. Its rounded yellow belly meets the water naturally, with small ripples around its base.'


def duck_body_mask(mask, rgb):
    """Remove feet at the belly seam on this demo's 320x240 prepared image.

    The seam is around row 178. Exclude red transition pixels above it while
    retaining the red beak, which is well above this lower-body region.
    """
    import torch
    rows = torch.arange(mask.shape[0], device=mask.device)[:, None]
    red, green, blue = (rgb + 1) / 2
    red_feet = (rows >= 170) & (red > 1.4 * green) & (red > 1.25 * blue)
    return mask & (rows < 178) & ~red_feet


def prepare(args, root):
    from dataclasses import replace
    import torch
    from scripts import evaluate_real_cache_mvp as mvp
    from scripts.composite_examples.camera_path import camera_path, load_camera_path

    settings = load_camera_path(args.camera_path or Path(__file__).with_name('trajectories') / f'{EXAMPLE}.json')
    arguments = [
        '--environment-batch', 'batch_0001', '--object-batch', 'batch_0000',
        '--box', '136', '34', '224', '178',
        '--target-base', '160', '204', '--object-height', '120',
    ]
    arguments += ['--trajectory', 'lateral', '--camera-travel', '0', '--output-dir', str(root / 'inputs')]
    export_previews = mvp.export_previews
    object_placement = mvp.object_placement
    segment_source = mvp.segment_source

    class BodyOnlySegmenter:
        def __init__(self, sam):
            self.sam = sam
            self.provenance = sam.provenance.with_settings(
                selection='duck_body_without_feet', body_bottom_row_exclusive=178,
                red_exclusion_min_row=170, red_to_green_ratio=1.4, red_to_blue_ratio=1.25,
            ) if sam.provenance is not None else None

        def segment(self, rgb, **options):
            options['prompts'] = [replace(
                group, name='Duck body',
                points=torch.tensor([[180., 145.], [180., 73.], [176., 188.], [178., 198.]]),
                point_labels=torch.tensor([1, 1, 0, 0]),
            ) for group in options['prompts']]
            prediction = self.sam.segment(rgb, **options)
            proposals = tuple(replace(p, mask=duck_body_mask(p.mask, rgb))
                              for p in prediction.proposals)
            if not proposals or not any(p.mask.any() for p in proposals):
                raise ValueError('Duck body segmentation is empty')
            return replace(prediction, proposals=proposals)

    def segment_body(source, sam, **options):
        # Keep environment segmentation unchanged; refine only the import mask.
        if 'environment_masks' not in options:
            sam = BodyOnlySegmenter(sam)
        return segment_source(source, sam, **options)

    def place_on_water(points, source_rows, environment, base_pixel, height):
        placement, old_depth = object_placement(points, source_rows, environment, base_pixel, height)
        u, v = base_pixel
        # Snap to the measured water point instead of the MVP's foreground offset.
        water_depth = float(environment.depth[v, u])
        placement[:3, :] *= water_depth / old_depth
        old_pivot = points[source_rows >= source_rows.max() - 2].median(dim=0).values
        bottom_pivot = points[source_rows == source_rows.max()].median(dim=0).values
        placement[:3, 3] += placement[:3, :3] @ (old_pivot - bottom_pivot)
        water_point = torch.linalg.solve(environment.intrinsics,
                                         torch.tensor([float(u), float(v), 1.])) * water_depth
        contact = placement[:3, :3] @ bottom_pivot + placement[:3, 3]
        if not torch.allclose(contact, water_point, atol=1e-5):
            raise ValueError('Duck base did not align with the water surface')
        print(f'Duck water contact: pixel=({u}, {v}), depth={water_depth:.6g}')
        return placement, water_depth

    def export_camera_path(cache, poses, intrinsics, root):
        scene = mvp.SceneSpec.load(root / 'scene.json')
        poses = camera_path(poses.shape[1], settings)
        scene.target_w2cs = poses
        scene.save(root / 'scene.json')
        (root / 'camera_path.json').write_text(json.dumps(
            settings, indent=2) + '\n')
        print(f'Camera path: {len(settings["poses"])} numeric poses')
        export_previews(cache, poses, intrinsics, root)

    mvp.export_previews = export_camera_path
    mvp.object_placement = place_on_water
    mvp.segment_source = segment_body
    try:
        mvp.main(arguments)
    finally:
        mvp.export_previews = export_previews
        mvp.object_placement = object_placement
        mvp.segment_source = segment_source

    # Convert the same path to 121 cameras at output resolution.
    import torch
    from scripts.composite_examples.camera_path import camera_path, load_camera_path
    from cosmos_predict1.diffusion.inference.composite_scene import SceneSpec

    root = root / 'inputs'
    scene = SceneSpec.load(root / 'scene.json')
    poses, intrinsics = scene.cameras()
    settings = json.loads((root / 'camera_path.json').read_text())
    target = camera_path(121, settings)
    h, w = scene.image_size
    k = intrinsics[:, :1].repeat(1, 121, 1, 1)
    for row, ratio in ((0, 1280 / w), (1, 704 / h)):
        k[..., row, :] *= ratio
        k[..., row, 2] += (ratio - 1) / 2
    scene.target_w2cs = target
    scene.target_intrinsics = k
    scene.image_size = (704, 1280)
    scene.save(root / 'scene_121.json')
    print(f'Saved {root / "scene_121.json"}')

def generate(root, trajectory=None, *, filter_points_threshold=1.0, outline_fill=False, foreground_masking=False,
             backface_culling=False, sv3d_mask_dir=None):
    scene_path = root / 'inputs/scene_121.json'
    if not scene_path.is_file():
        raise FileNotFoundError(f'Missing {scene_path}; prepare this example first')
    if trajectory is not None:
        from scripts.composite_examples.camera_path import camera_path, load_camera_path
        from cosmos_predict1.diffusion.inference.composite_scene import SceneSpec
        scene = SceneSpec.load(scene_path)
        scene.target_w2cs = camera_path(121, load_camera_path(trajectory))
        scene_path = root / 'inputs/scene_121_camera_override.json'
        scene.save(scene_path)
    prompt = PROMPT
    prompt += ' The camera follows the supplied camera trajectory with visible depth parallax.'
    command = [
        sys.executable, '-m', 'cosmos_predict1.diffusion.inference.gen3c_composite',
        '--scene_spec', str(scene_path),
        '--checkpoint_dir', os.environ.get('CHECKPOINT_DIR', 'checkpoints'),
        *mask_arguments(filter_points_threshold=filter_points_threshold, outline_fill=outline_fill,
                        foreground_masking=foreground_masking, backface_culling=backface_culling,
                        sv3d_mask_dir=sv3d_mask_dir),
        '--prompt', prompt, '--num_video_frames', '121', '--height', '704', '--width', '1280',
        '--fps', '24', '--guidance', os.environ.get('GUIDANCE', '1'),
        '--seed', os.environ.get('SEED', '1'), '--num_steps', os.environ.get('NUM_STEPS', '35'),
        '--offload_diffusion_transformer', '--offload_tokenizer',
        '--offload_text_encoder_model', '--offload_guardrail_models', '--disable_guardrail',
        '--video_save_folder', str(root), '--video_save_name', EXAMPLE,
    ]
    with (root / 'inference.log').open('w') as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
    manifest = json.loads((root / f'{EXAMPLE}_review/generation.json').read_text())
    if manifest.get('status') != 'saved' or not Path(manifest.get('final_video', '')).is_file():
        raise RuntimeError(f'Generation did not save a video: {manifest.get("status")}')


def main():
    args = parse_args()
    os.chdir(REPO_ROOT)
    os.environ['PYTHONPATH'] = str(REPO_ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    if os.environ.get('CONDA_PREFIX'):
        os.environ.setdefault('CUDA_HOME', os.environ['CONDA_PREFIX'])
    pass
    output_dir = (args.output_dir or Path('outputs') / f'{EXAMPLE}_{datetime.now():%Y%m%d_%H%M%S}').resolve()
    root = output_dir / EXAMPLE
    reuse_scene = args.generate_only or (args.pix2gestalt_only and (root / 'inputs/scene_121.json').is_file())
    preflight(args, needs_preparation=not reuse_scene)
    root.mkdir(parents=True, exist_ok=True)
    print(f'Outputs: {output_dir}', flush=True)
    if not reuse_scene:
        with log_output(root / 'prepare.log'):
            prepare(args, root)
    trajectory_override = args.camera_path if reuse_scene else None
    mask_options = dict(filter_points_threshold=args.filter_points_threshold, outline_fill=args.outline_fill,
                        foreground_masking=args.foreground_masking, backface_culling=args.backface_culling)
    if args.pix2gestalt_only:
        with log_output(root / 'occlusion.log'):
            preview_masks(root, trajectory_override, **mask_options)
    elif not args.prepare_only:
        generate(root, trajectory_override, sv3d_mask_dir=args.sv3d_mask_dir, **mask_options)
    print(f'Completed {EXAMPLE}. Outputs: {output_dir}')


if __name__ == '__main__':
    main()
