"""Inference adapter for Amazon Science's released C2F-Seg MOViD-A video model.

The MaskGIT inference schedule follows the Apache-2.0 upstream implementation
at https://github.com/amazon-science/c2f-seg/blob/817d656/src/video_model.py.
Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""

import math
import os
from pathlib import Path
import sys

import cv2
import torch
from torch.nn import functional as F


_DATASET = 'MOViD_A'
_SIZE = 256
_SEQUENCE_LENGTH = 24
_MODEL_FILES = (f'c2f_seg_{_DATASET}.pth', f'vqgan_{_DATASET}.pth')


class C2FSegPredictor:
    """Predict one target-resolution silhouette for each isolated render."""

    sequence_length = _SEQUENCE_LENGTH

    def __init__(self, checkpoint_dir, *, device, seed=42):
        self.checkpoint_dir = Path(checkpoint_dir).expanduser().resolve()
        self.upstream = Path(os.environ.get('C2F_SEG_REPO', 'checkpoints/c2f-seg')).expanduser().resolve()
        for path in [*(self.checkpoint_dir / name for name in _MODEL_FILES),
                     self.upstream / 'src' / 'video_component.py']:
            if not path.is_file():
                raise FileNotFoundError(f'Missing {path}; see docs/C2F_SEG_INTEGRATION.md')
        if not 0 <= seed < 2**32:
            raise ValueError('C2F-Seg seed must be in [0, 2**32)')
        self.device = torch.device(device)
        self.seed = seed
        self._model = None

    @property
    def metadata(self):
        return dict(name='C2F-Seg', dataset=_DATASET, checkpoints=str(self.checkpoint_dir),
                    clip_frames=self.sequence_length, seed=self.seed)

    @torch.no_grad()
    def predict_sequence(self, rgb, observed):
        """Use neighboring rendered frames as temporal context for mask completion."""
        if not 1 <= len(observed) <= self.sequence_length or len(rgb) != len(observed):
            raise ValueError('C2F-Seg expects matching RGB and coverage clips of up to 24 frames')
        silhouettes = torch.stack(tuple(observed))
        crops = [_expanded_box(mask) for mask in observed]
        visible_crops = [crop for crop in crops if crop is not None]
        if not visible_crops:
            return silhouettes
        max_h = max(bottom - top for top, bottom, _, _ in visible_crops)
        max_w = max(right - left for _, _, left, right in visible_crops)
        count = len(crops)
        images = torch.zeros((self.sequence_length, 3, _SIZE, _SIZE), device=self.device)
        masks = torch.zeros_like(images[:, :1])
        sizes = []
        for index, (image, mask, crop) in enumerate(zip(rgb, observed, crops)):
            if crop is None:
                sizes.append(None)
                continue
            top, bottom, left, right = crop
            size = (max(1, round(_SIZE * (bottom - top) / max_h)),
                    max(1, round(_SIZE * (right - left) / max_w)))
            sizes.append(size)
            resized_h, resized_w = size
            patch = image[:, top:bottom, left:right].to(self.device, dtype=torch.float32)
            modal = mask[top:bottom, left:right].to(self.device, dtype=torch.float32)
            images[index, :, :resized_h, :resized_w] = F.interpolate(
                ((patch + 1) * 0.5).clamp(0, 1)[None], size=size,
                mode='bilinear', align_corners=False, antialias=True,
            )[0]
            masks[index, :, :resized_h, :resized_w] = F.interpolate(
                modal[None, None], size=size, mode='nearest-exact',
            )[0]
        images[count:] = images[count - 1]
        masks[count:] = masks[count - 1]
        predictions = self._infer(images, masks)

        for index, (crop, size) in enumerate(zip(crops, sizes)):
            if crop is None:
                continue
            top, bottom, left, right = crop
            resized_h, resized_w = size
            prediction = F.interpolate(
                predictions[index:index + 1, :, :resized_h, :resized_w],
                size=(bottom - top, right - left), mode='bilinear', align_corners=False,
            )[0, 0] > 0.5
            silhouettes[index, top:bottom, left:right] |= prediction.to(silhouettes.device)
        return silhouettes

    def _infer(self, images, masks):
        if self.device.type != 'cuda':
            raise ValueError('The upstream C2F-Seg video transformer requires CUDA')
        # The original temporal attention allocates masks on the current CUDA device.
        with torch.cuda.device(self.device), torch.random.fork_rng(devices=[torch.cuda.current_device()]), \
                torch.autocast(device_type='cuda', enabled=False):
            torch.random.default_generator.manual_seed(self.seed)
            torch.cuda.manual_seed(self.seed)
            if self._model is None:
                self._model = _load_model(self.upstream, self.checkpoint_dir, self.device)
                torch.random.default_generator.manual_seed(self.seed)
                torch.cuda.manual_seed(self.seed)
            return _predict_masks(*self._model, images, masks)


def _expanded_box(mask):
    x, y, width, height = cv2.boundingRect(mask.cpu().numpy().astype('uint8'))
    if width == 0:
        return None
    h, w = mask.shape
    return (max(0, y - height // 2), min(h, y + height + (height + 1) // 2),
            max(0, x - width // 2), min(w, x + width + (width + 1) // 2))


def _load_model(upstream, checkpoints, device):
    # Keep the optional upstream source out of the import path until inference.
    sys.path.insert(0, str(upstream))
    try:
        from src.video_component import MaskedTransformer, Refine_Module, base_resnet
        from taming_src.taming_models import VQModel
        from torchvision.models import resnet50
        from utils.utils import Config
    finally:
        sys.path.pop(0)

    def config_for(name):
        config_path = checkpoints / name
        if not config_path.is_file():
            config_path = upstream / 'configs' / name
        return Config(str(config_path))

    config = config_for(f'c2f_seg_{_DATASET}.yml')
    if (config.window_length, config.patch_H, config.patch_W) != (_SEQUENCE_LENGTH, _SIZE, _SIZE):
        raise ValueError('C2F-Seg requires the MOViD-A 24-frame, 256 × 256 video config')
    vq_config = config_for(f'vqgan_{_DATASET}.yml')
    vq_config.device = torch.device('cpu')

    class ImageEncoder(base_resnet):
        def __init__(self):
            torch.nn.Module.__init__(self)
            # All ResNet weights are in the released segmentation checkpoint.
            self.model = resnet50(weights=None)
            self.model.layer4[0].downsample[0].stride = (1, 1)
            self.model.layer4[0].conv2.stride = (1, 1)

    vq_model = VQModel(vq_config)
    transformer = MaskedTransformer(config)
    encoder = ImageEncoder()
    refinement = Refine_Module()
    vq_state = torch.load(checkpoints / _MODEL_FILES[1], map_location='cpu', weights_only=True)
    vq_model.load_state_dict(vq_state['g_model'])
    del vq_state
    state = torch.load(checkpoints / _MODEL_FILES[0], map_location='cpu', weights_only=True)
    encoder.load_state_dict({key.removeprefix('encoder.'): value for key, value in state['img_encoder'].items()})
    transformer.load_state_dict(state['model'])
    refinement.load_state_dict(state['refine'])
    return (*(module.eval().to(device) for module in (vq_model, transformer, encoder, refinement)), config.vocab_size)


def _predict_masks(vq_model, transformer, encoder, refinement, mask_token, images, masks):
    features = encoder(images)
    quantized, _, info = vq_model.encode(masks)
    frames, channels, h, w = quantized.shape
    visible_tokens = info[2].reshape(frames, -1)
    tokens = torch.full_like(visible_tokens, mask_token)
    for step in range(1, 4):
        logits = transformer(features[-1], visible_tokens, tokens)[..., :-1]
        top_logits = logits.topk(3, dim=-1).values
        probabilities = logits.masked_fill(logits < top_logits[..., -1:], -torch.inf).softmax(-1)
        unknown = tokens == mask_token
        filled = torch.where(unknown, torch.distributions.Categorical(probabilities).sample(), tokens)
        if step < 3:
            confidence = probabilities.gather(-1, filled.unsqueeze(-1)).squeeze(-1).log()
            noise = torch.distributions.Gumbel(0, 1).sample(confidence.shape).to(confidence.device)
            confidence = (confidence + 4.5 * (1 - step / 3) * noise).masked_fill(~unknown, torch.inf)
            remaining = math.floor(tokens.shape[-1] * math.cos(step * math.pi / 6))
            remaining = (unknown.sum(-1, keepdim=True) - 1).clamp(min=1, max=remaining)
            cutoff = confidence.sort(-1).values.gather(-1, remaining)
            tokens = filled.masked_fill(confidence < cutoff, mask_token)
    latent = vq_model.quantize.get_codebook_entry(filled.flatten(), shape=(frames, h, w, channels))
    coarse = vq_model.decode(latent).mean(dim=1, keepdim=True).clamp(0, 1)
    _, amodal = refinement(features, coarse)
    return F.interpolate(amodal, size=coarse.shape[-2:], mode='nearest').sigmoid() + coarse
