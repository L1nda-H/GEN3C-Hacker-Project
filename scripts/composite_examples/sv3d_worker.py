"""Run SV3D_p and foreground segmentation in the Stability AI environment."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def synthesize(reference, requirements, repo, checkpoint, steps, decoding_frames, device, seed):
    """Yield one batch per request, using the official SV3D_p configuration."""
    import torch
    from omegaconf import OmegaConf

    sys.path.insert(0, str(repo))
    from sgm.util import instantiate_from_config

    device = torch.device(device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('SV3D_p requires a CUDA-enabled Stability AI environment')
    config = OmegaConf.load(repo / 'scripts/sampling/configs/sv3d_p.yaml')
    params = config.model.params
    params.ckpt_path = str(checkpoint)
    params.conditioner_config.params.emb_models[0].params.open_clip_embedding_config.params.init_device = str(device)
    params.sampler_config.params.num_steps = steps
    params.sampler_config.params.guider_config.params.num_frames = 21

    image = torch.from_numpy(np.array(reference)).to(device, dtype=torch.float32).permute(2, 0, 1)[None]
    image = image / 127.5 - 1
    with torch.cuda.device(device):
        with torch.device(device):
            model = instantiate_from_config(config.model).to(device).eval()
        model.en_and_decode_n_samples_a_time = decoding_frames
        generator = torch.Generator(device=device)
        for clip in requirements:
            generator.manual_seed(seed)
            # The last slot always corresponds to the source photo. The planner
            # orders azimuth/elevation pairs together and restores scene indices.
            with torch.no_grad(), torch.autocast('cuda'):
                batch = {
                    'cond_frames_without_noise': image,
                    'cond_frames': image + 1e-5 * torch.randn(image.shape, device=device, generator=generator),
                    'cond_aug': torch.full((len(clip),), 1e-5, device=device),
                    'azimuths_rad': torch.tensor(np.deg2rad([entry['azimuth'] for entry in clip]),
                                                 dtype=torch.float32, device=device),
                    'polars_rad': torch.tensor(np.deg2rad([90 - entry['elevation'] for entry in clip]),
                                               dtype=torch.float32, device=device),
                    'num_video_frames': 21,
                }
                cond, uncond = model.conditioner.get_unconditional_conditioning(
                    batch, force_uc_zero_embeddings=['cond_frames', 'cond_frames_without_noise'],
                )
                for conditioning in (cond, uncond):
                    for key in ('crossattn', 'concat'):
                        conditioning[key] = conditioning[key].repeat_interleave(21, dim=0)

                indicators = torch.zeros(2, 21, device=device)

                def denoise(latent, sigma, conditioning):
                    return model.denoiser(model.model, latent, sigma, conditioning,
                                          image_only_indicator=indicators, num_video_frames=21)

                noise = torch.randn((21, 4, 72, 72), device=device, generator=generator)
                latents = model.sampler(denoise, noise, cond=cond, uc=uncond)
                rgb = model.decode_first_stage(latents)[:-1]
                result = ((rgb.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            yield result


def save_png(image, path):
    temporary = path.with_suffix('.tmp')
    image.save(temporary, format='PNG')
    temporary.replace(path)


def run(args):
    from rembg import new_session, remove

    plan = json.loads((args.output_dir / 'plan.json').read_text())
    raw = args.output_dir / 'raw'
    raw.mkdir(exist_ok=True)
    pending = [clip for clip in plan['clips'] if any(
        not (raw / f"{entry['frame']:06d}.png").is_file() for entry in clip[:-1]
    )]
    if pending:
        reference = Image.open(args.output_dir / 'reference.png').convert('RGB')
        for clip, images in zip(pending, synthesize(reference, pending, args.repo, args.checkpoint,
                                                    plan['steps'], args.decode_frames, args.device, plan['seed']),
                                strict=True):
            if len(images) != 20:
                raise RuntimeError('SV3D_p must return 20 novel frames per clip')
            for entry, rgb in zip(clip[:-1], images, strict=True):
                path = raw / f"{entry['frame']:06d}.png"
                if not path.exists():
                    save_png(Image.fromarray(rgb), path)
            print(f"Saved SV3D RGB through target frame {max(e['frame'] for e in clip[:-1])}",
                  flush=True)

    targets = [entry['frame'] for clip in plan['clips'] for entry in clip[:-1]]
    pending_masks = [index for index in targets if not (raw / f'{index:06d}_mask.png').is_file()]
    if pending_masks:
        session = new_session(plan['segment_model'], providers=['CPUExecutionProvider'])
        for index in pending_masks:
            rgb = Image.open(raw / f'{index:06d}.png').convert('RGB')
            mask = remove(rgb, session=session, only_mask=True).convert('L')
            save_png(mask, raw / f'{index:06d}_mask.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('repo', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--decode-frames', type=int, default=2)
    run(parser.parse_args())
