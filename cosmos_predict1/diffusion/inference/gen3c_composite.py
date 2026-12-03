"""CLI for static object/environment composition using pretrained GEN3C."""

import argparse
from contextlib import closing, nullcontext
import json
from pathlib import Path
import subprocess

import torch

from cosmos_predict1.diffusion.inference.composite_scene import SceneSpec, build_composite_scene
from cosmos_predict1.diffusion.inference.gen3c_composite_pipeline import Gen3cCompositePipeline


def create_parser():
    # Defer heavyweight diffusion dependencies so scene tooling remains CPU usable.
    from cosmos_predict1.diffusion.inference.inference_utils import add_common_arguments, remove_argument
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    for name in ('disable_prompt_upsampler', 'offload_prompt_upsampler', 'tokenizer_dir'):
        remove_argument(parser, name)
    parser.add_argument('--scene_spec', required=True, help='SceneSpec JSON')
    parser.add_argument('--filter_points_threshold', type=float, default=1.0,
                        help='Reject source points at depth discontinuities. Use 0.05 for the GEN3C filter '
                             'or 1.0 to disable (default).')
    parser.add_argument('--backface-culling', action='store_true',
                        help='Render object pixel cells only from their source-facing side')
    parser.add_argument('--seed_removal_mask', help='Optional source-resolution grayscale mask of already removed geometry')
    parser.add_argument('--seed_plane_depths', type=json.loads,
                        help='JSON object mapping source_id:instance_id to source-camera plane depth')
    predictor = parser.add_mutually_exclusive_group()
    predictor.add_argument('--pix2gestalt_checkpoint', '--pix2gestalt-checkpoint', type=Path,
                           help='Enable amodal masking with this pix2gestalt checkpoint')
    predictor.add_argument('--outline_fill', '--outline-fill', action='store_true',
                           help='Mark enclosed gaps in isolated object renders as unknown')
    predictor.add_argument('--sv3d-mask-dir', type=Path, help='Use precomputed, aligned SV3D silhouettes')
    parser.add_argument('--foreground_masking', '--foreground-masking', action='store_true',
                        help='Clear environment coverage behind source depth edges')
    parser.add_argument('--pix2gestalt_seed', '--pix2gestalt-seed', type=int, default=0,
                        help='Independent pix2gestalt prediction seed')
    parser.add_argument('--pix2gestalt_steps', '--pix2gestalt-steps', type=int, default=50,
                        help='pix2gestalt DDIM steps per object and frame (default: 50)')
    parser.add_argument('--checkpoint_revision', help='Immutable checkpoint revision; otherwise hash model.pt')
    return parser


def _load_prompts(args):
    if args.batch_input_path:
        from cosmos_predict1.utils.io import read_prompts_from_file
        prompts = read_prompts_from_file(args.batch_input_path)
    else:
        prompts = [{'prompt': args.prompt}]
    if not prompts or any(not isinstance(entry.get('prompt'), str) or not entry['prompt'].strip()
                          for entry in prompts):
        raise ValueError('Composite generation requires a nonempty explicit prompt for every entry')
    return prompts


def demo(args, scene_spec=None):
    if scene_spec is not None and getattr(args, 'scene_spec', None):
        raise ValueError('Supply a Python SceneSpec or --scene_spec, not both')
    if scene_spec is None and not getattr(args, 'scene_spec', None):
        raise ValueError('A SceneSpec or --scene_spec is required')
    scene = scene_spec if scene_spec is not None else SceneSpec.load(args.scene_spec)
    scene.validate()
    if any(getattr(args, key, None) is not None for key in ('npz_path', 'labels_path', 'selected_ids')):
        raise ValueError('Composite generation does not accept legacy source inputs')
    if tuple(scene.image_size) != (args.height, args.width):
        raise ValueError('Scene target dimensions must match --height/--width')
    if (args.num_video_frames < 121 or (args.num_video_frames - 1) % 120
            or args.num_video_frames > scene.cameras()[0].shape[1]):
        raise ValueError('Trajectory must cover num_video_frames = 120*N+1, N >= 1')
    prompts = _load_prompts(args)
    # Validate the seed before loading diffusion weights or initializing ranks.
    from cosmos_predict1.diffusion.inference.composite_seed import build_image_space_seed
    poses, intrinsics = scene.cameras()
    threshold = getattr(args, 'filter_points_threshold', 1.0)
    composite = build_composite_scene(scene, filter_points_threshold=threshold)
    build_image_space_seed(scene, composite, poses[0, 0], intrinsics[0, 0],
                           plane_depths=getattr(args, 'seed_plane_depths', None),
                           removal_mask=getattr(args, 'seed_removal_mask', None))
    del composite
    from cosmos_predict1.diffusion.inference.gen3c_pipeline import Gen3cPipeline
    from cosmos_predict1.utils import misc
    from cosmos_predict1.utils.model_config import model_config_session

    misc.set_random_seed(args.seed)
    distributed_started = False
    try:
        if args.num_gpus > 1:
            from megatron.core import parallel_state
            from cosmos_predict1.utils import distributed
            distributed.init()
            distributed_started = True
            parallel_state.initialize_model_parallel(context_parallel_size=args.num_gpus)
        with model_config_session():
            pipeline = Gen3cPipeline(
                inference_type='video2world', checkpoint_dir=args.checkpoint_dir,
                checkpoint_name='Gen3C-Cosmos-7B', enable_prompt_upsampler=False,
                offload_network=args.offload_diffusion_transformer,
                offload_tokenizer=args.offload_tokenizer,
                offload_text_encoder_model=args.offload_text_encoder_model,
                offload_guardrail_models=args.offload_guardrail_models,
                disable_guardrail=args.disable_guardrail,
                disable_prompt_encoder=args.disable_prompt_encoder,
                guidance=args.guidance, num_steps=args.num_steps,
                height=args.height, width=args.width, fps=args.fps,
                num_video_frames=121, seed=args.seed,
            )
            if args.num_gpus > 1:
                pipeline.model.net.enable_context_parallel(parallel_state.get_context_parallel_group())
            return _save_generations(args, pipeline, scene, torch.device('cuda'), prompts=prompts)
    finally:
        if distributed_started:
            parallel_state.destroy_model_parallel()
            import torch.distributed as dist
            dist.destroy_process_group()


def _save_generations(args, pipeline, scene, device, *, prompts=None):
    from cosmos_predict1.utils import log
    from cosmos_predict1.utils.io import save_video
    from cosmos_predict1.diffusion.inference.instance_segmentation import file_sha256

    prompts = _load_prompts(args) if prompts is None else prompts
    output_dir = Path(args.video_save_folder)
    output_dir.mkdir(parents=True, exist_ok=True)
    is_writer = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parents[3], check=False).stdout.strip()
    settings = {key: getattr(args, key, None) for key in (
        'seed', 'guidance', 'num_steps', 'fps', 'height', 'width', 'num_gpus',
        'disable_guardrail', 'disable_prompt_encoder',
        'offload_diffusion_transformer', 'offload_tokenizer', 'offload_text_encoder_model',
        'offload_guardrail_models',
    )}
    settings.update(code_revision=revision, checkpoint_dir=str(Path(args.checkpoint_dir).resolve()),
                    checkpoint_name='Gen3C-Cosmos-7B', checkpoint_revision=getattr(args, 'checkpoint_revision', None),
                    enable_prompt_upsampler=False)
    if is_writer and not settings['checkpoint_revision']:
        settings['checkpoint_revision'] = 'sha256:' + file_sha256(
            Path(args.checkpoint_dir) / 'Gen3C-Cosmos-7B' / 'model.pt')
    predictor = None
    predictor_context = nullcontext()
    threshold = getattr(args, 'filter_points_threshold', 1.0)
    backface_culling = getattr(args, 'backface_culling', False)
    if getattr(args, 'outline_fill', False):
        from cosmos_predict1.diffusion.inference.composite_occlusion import OutlineFillPredictor

        predictor = OutlineFillPredictor()
    elif getattr(args, 'pix2gestalt_checkpoint', None) is not None:
        from cosmos_predict1.diffusion.inference.pix2gestalt_predictor import Pix2GestaltPredictor

        predictor = Pix2GestaltPredictor(
            args.pix2gestalt_checkpoint, device=device, seed=getattr(args, 'pix2gestalt_seed', 0),
            steps=getattr(args, 'pix2gestalt_steps', 50),
        )
        predictor_context = closing(predictor)
    elif getattr(args, 'sv3d_mask_dir', None) is not None:
        from cosmos_predict1.diffusion.inference.composite_occlusion import SV3DMaskPredictor

        predictor = SV3DMaskPredictor(args.sv3d_mask_dir, scene, backface_culling=backface_culling,
                                      filter_points_threshold=threshold)
    composite_pipeline = Gen3cCompositePipeline(pipeline)
    if is_writer:
        for source in scene.to_dict()['sources']:
            log.info(f'Composite source: {json.dumps(source)}')
    settings['filter_points_threshold'] = threshold
    composite = build_composite_scene(scene, device=device, filter_points_threshold=threshold,
                                      backface_culling=backface_culling)
    with predictor_context:
        for index, entry in enumerate(prompts):
            prompt = entry.get('prompt')
            name = str(index) if args.batch_input_path else args.video_save_name
            review_dir = output_dir / f'{name}_review'
            output = composite_pipeline.generate(
                scene, prompt=prompt, negative_prompt=args.negative_prompt, prepared_composite=composite,
                num_frames=args.num_video_frames, device=device, review_dir=review_dir,
                generation_settings=settings,
                seed_plane_depths=getattr(args, 'seed_plane_depths', None),
                seed_removal_mask=getattr(args, 'seed_removal_mask', None),
                occlusion_predictor=predictor,
                foreground_masking=getattr(args, 'foreground_masking', False),
            )
            if output is None:
                log.critical('Guardrail blocked composite generation.')
                continue
            if not is_writer:
                continue
            video, final_prompt = output
            video_path = output_dir / f'{name}.mp4'
            save_video(video=video, fps=args.fps, H=args.height, W=args.width,
                       video_save_quality=5, video_save_path=str(video_path))
            (review_dir / 'prompt.txt').write_text(final_prompt or '')
            manifest_path = review_dir / 'generation.json'
            manifest = json.loads(manifest_path.read_text())
            manifest.update(status='saved', final_video=str(video_path.resolve()))
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
            log.info(f'Saved composite video to {video_path}; review artifacts in {review_dir}')


if __name__ == '__main__':
    demo(create_parser().parse_args())
