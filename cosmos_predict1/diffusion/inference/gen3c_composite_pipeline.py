"""Composite conditioning at the GEN3C entry-point boundary (no cache updates)."""

from pathlib import Path

import numpy as np
import torch

from cosmos_predict1.diffusion.inference.cache3d_composite import combine_visible_buffers
from cosmos_predict1.diffusion.inference.composite_scene import SceneSpec, build_composite_scene
from cosmos_predict1.diffusion.inference.composite_review import save_manifest, save_render, source_manifest
from cosmos_predict1.diffusion.inference.composite_review import (
    predict_and_save_occlusion, save_occlusion_review, save_seed_result,
)
from cosmos_predict1.diffusion.inference.composite_occlusion import (
    apply_missing_object_masks, foreground_missing_mask,
)
from cosmos_predict1.diffusion.inference.composite_seed import build_image_space_seed


class Gen3cCompositePipeline:
    """Static composition pipeline wrapping the existing pretrained diffusion API.

    Construct with an initialized Gen3cPipeline. This owns scene conditioning,
    seed selection, chunk continuation and review outputs, while diffusion owns
    model weights and its existing generate() tensor contract.
    """

    def __init__(self, diffusion_pipeline):
        self.diffusion_pipeline = diffusion_pipeline

    @torch.no_grad()
    def generate(self, scene: SceneSpec, *, prompt, negative_prompt=None,
                 num_frames=None, device='cuda', review_dir,
                 generation_settings=None, prepared_composite=None, seed_plane_depths=None,
                 seed_removal_mask=None, occlusion_predictor=None, foreground_masking=False):
        """Return normal pipeline output, or None if any chunk is guardrail-blocked.

        The first seed is always a complete image-space composite of source RGB.
        Its camera must match the environment source camera and covered field of view.
        Warp conditioning fuses all visible sources into one RGB video and coverage mask.
        Later chunks use the preceding generated frame and overlap by one frame.
        prepared_composite may supply a validated snapshot of this scene for a
        batch of prompts. Source artifacts must remain unchanged during the batch.
        """
        pipeline = self.diffusion_pipeline
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Composite generation requires a nonempty explicit prompt")
        scene.validate()
        chunk_size = pipeline.model.chunk_size
        if type(chunk_size) is not int or chunk_size < 2:
            raise ValueError("GEN3C chunk size must be an integer greater than one")
        if getattr(pipeline, 'num_video_frames', chunk_size) != chunk_size:
            raise ValueError("Diffusion num_video_frames must match the model chunk size")
        if type(pipeline.model.frame_buffer_max) is not int or pipeline.model.frame_buffer_max < 1:
            raise ValueError("GEN3C must accept at least one conditioning buffer")
        if (pipeline.height, pipeline.width) != tuple(scene.image_size):
            raise ValueError("Scene target size must match the generation model; resizing is forbidden")
        poses, intrinsics = scene.cameras(device)
        num_frames = poses.shape[1] if num_frames is None else num_frames
        if (type(num_frames) is not int or num_frames < chunk_size or num_frames > poses.shape[1]
                or (num_frames - 1) % (chunk_size - 1)):
            raise ValueError("Trajectory length must cover complete chunks with one-frame overlap")
        composite = (build_composite_scene(scene, device=device)
                     if prepared_composite is None else prepared_composite)
        source_ids = composite.conditioning_source_ids
        review_dir = Path(review_dir)
        distributed = torch.distributed.is_initialized()
        is_writer = not distributed or torch.distributed.get_rank() == 0
        if is_writer:
            review_dir.mkdir(parents=True, exist_ok=True)
            scene.save(review_dir / 'scene.json')
        settings = {name: getattr(pipeline, name, None) for name in (
            'checkpoint_dir', 'checkpoint_name', 'seed', 'guidance', 'num_steps', 'height', 'width', 'fps',
        )}
        settings.update(generation_settings or {})
        settings['torch_version'] = str(torch.__version__)
        manifest = dict(status='rendering', sources=source_manifest(scene, composite) if is_writer else [],
                        prompt=prompt, negative_prompt=negative_prompt,
                        generation_settings=settings, num_frames=num_frames,
                        chunk_size=chunk_size, frame_buffer_max=pipeline.model.frame_buffer_max,
                        generated_cache_updates=False, seed_hole_fill=None,
                        seed_strategy='image_space',
                        conditioning_source_ids=source_ids,
                        conditioning_strategy='fused_rgb_coverage',
                        conditioning_visibility='joint_nearest_surface',
                        depth_tolerance=composite.depth_tolerance,
                        renderer=composite.render_settings)

        def record(**changes):
            manifest.update(changes)
            if is_writer:
                save_manifest(review_dir, manifest)

        use_occlusion = occlusion_predictor is not None or foreground_masking
        if use_occlusion and is_writer:
            manifest['occlusion'] = dict(
                chunks=[],
            )
            if occlusion_predictor is not None:
                manifest['occlusion']['predictor'] = getattr(
                    occlusion_predictor, 'metadata', {'name': type(occlusion_predictor).__name__})
            if foreground_masking:
                manifest['occlusion']['foreground_masking'] = True
        record()
        segments = []
        last_frame = None
        completed_frames = 0
        final_prompt = prompt
        try:
            initial_seed = build_image_space_seed(
                scene, composite, poses[0, 0], intrinsics[0, 0],
                plane_depths=seed_plane_depths, removal_mask=seed_removal_mask)
            record(seed_metadata=initial_seed.metadata, seed_coverage=initial_seed.metadata['completeness'])
            if is_writer:
                save_seed_result(review_dir, initial_seed)
            boundary = {}
            environment_slot = (source_ids.index(composite.environment_source_id)
                                if composite.environment_source_id in source_ids else None)
            render_options = {'include_environment_winner': True} if use_occlusion else {}
            for start in range(0, num_frames - 1, chunk_size - 1):
                end = start + chunk_size
                chunk_poses, chunk_intrinsics = poses[:, start:end], intrinsics[:, start:end]
                rendered = composite.render_conditioning(chunk_poses, chunk_intrinsics,
                                                          start_frame_idx=start,
                                                          include_depth=is_writer or foreground_masking,
                                                          **render_options)
                rgb, coverage = rendered['rgb'], rendered['coverage']
                if is_writer:
                    save_render(review_dir, start, rendered)
                if use_occlusion:
                    foreground = None
                    if foreground_masking:
                        foreground = foreground_missing_mask(
                            composite, chunk_poses, chunk_intrinsics, rendered, environment_slot)
                    missing = foreground
                    if occlusion_predictor is not None:
                        missing, boundary = self._predict_missing(
                            composite, chunk_poses, chunk_intrinsics, start, occlusion_predictor,
                            boundary, review_dir / f'occlusion_objects_{start:06d}', is_writer, distributed,
                            fps=settings.get('fps') or 24,
                        )
                        if foreground is not None:
                            missing |= foreground
                    cleared = apply_missing_object_masks(rendered, missing, environment_slot)
                    if is_writer:
                        save_occlusion_review(review_dir, start, rendered, missing, cleared, foreground=foreground)
                        manifest['occlusion']['chunks'].append(dict(
                            start=start, cleared_pixels=cleared.sum(dim=(1, 2)).tolist()))
                        record()
                    del missing, cleared, foreground
                del rendered  # Release review depth before fusing RGB and coverage.
                rgb, coverage = combine_visible_buffers(rgb, coverage)
                if start == 0:
                    record(initial_warp_coverage=float(coverage[:, :1].float().mean()))
                    seed = initial_seed.rgb.to(device=device).clone()
                    del initial_seed
                else:
                    seed = torch.as_tensor(last_frame.copy(), device=device, dtype=torch.float32)
                    seed = (seed.permute(2, 0, 1)[None, :, None] / 127.5) - 1
                output = pipeline.generate(prompt=prompt, image_path=seed, negative_prompt=negative_prompt,
                                           rendered_warp_images=rgb, rendered_warp_masks=coverage)
                del rgb, coverage, seed  # No previous chunk remains live during the next render.
                if output is None:
                    record(status='blocked', blocked_chunk=start)
                    return None
                segment, final_prompt = output
                if segment.shape != (chunk_size, *scene.image_size, 3) or segment.dtype != np.uint8:
                    raise ValueError("GEN3C output must be uint8 [chunk_size,H,W,3]")
                last_frame = segment[-1]
                segments.append(segment if start == 0 else segment[1:])
                completed_frames += len(segments[-1])
                record(status='generating', completed_frames=completed_frames)
        except Exception as error:
            record(status='failed', error=str(error))
            raise
        video = segments[0] if len(segments) == 1 else np.concatenate(segments, axis=0)
        record(status='generated', final_prompt=final_prompt)
        return video, final_prompt

    @staticmethod
    def _predict_missing(composite, poses, intrinsics, start, predictor, boundary, review_dir,
                         is_writer, distributed, *, fps):
        error = None
        if is_writer:
            try:
                missing, boundary = predict_and_save_occlusion(
                    composite, poses, intrinsics, start, predictor, boundary, review_dir, fps=fps,
                )
            except Exception as exc:
                error = exc
        else:
            missing = torch.empty((poses.shape[1], *composite.image_size), dtype=torch.bool, device=poses.device)

        if distributed:
            success = torch.tensor(error is None, dtype=torch.uint8, device=poses.device)
            torch.distributed.broadcast(success, src=0)
            if not success.item() and error is None:
                raise RuntimeError("Amodal prediction failed on rank 0")
            if success.item():
                torch.distributed.broadcast(missing, src=0)
        if error is not None:
            raise error
        return missing, boundary
