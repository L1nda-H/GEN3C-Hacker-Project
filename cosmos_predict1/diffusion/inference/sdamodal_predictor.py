"""In-memory inference for the released SDAmodal checkpoint.

The network layout, DIFT feature taps and image-space transforms follow the
SDAmodal release at https://github.com/Championchess/Amodal-Completion-in-the-Wild.
"""

from math import sqrt
from pathlib import Path

import cv2
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from cosmos_predict1.diffusion.inference.instance_segmentation import file_sha256


def _conv_pair(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class _ConvPair(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = _conv_pair(in_channels, out_channels)

    def forward(self, value):
        return self.conv(value)


class _DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = _ConvPair(in_channels, out_channels)

    def forward(self, value, skip):
        value = F.interpolate(value, scale_factor=2, mode='bilinear', align_corners=True)
        return self.conv(torch.cat((skip, value), dim=1))


class _SDAmodal(nn.Module):
    """Checkpoint-compatible one-channel UNet with four DIFT skip connections."""

    def __init__(self):
        super().__init__()
        self.inc = nn.Module()
        self.inc.conv = _ConvPair(1, 32)
        channels = (32, 64, 128, 256, 512, 512)
        for index, (incoming, outgoing) in enumerate(zip(channels, channels[1:]), 1):
            block = nn.Module()
            block.mpconv = nn.Sequential(nn.MaxPool2d(2), _ConvPair(incoming, outgoing))
            setattr(self, f'down{index}', block)

        for index, incoming in enumerate((1280, 1280, 640, 320)):
            setattr(self, f'reduce_dim_{index}', nn.Sequential(
                nn.Conv2d(incoming, 256, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            ))

        for index, (incoming, outgoing) in enumerate(
                ((1536, 256), (768, 128), (512, 64), (128, 32), (64, 32))):
            setattr(self, f'up{index}', _DecoderBlock(incoming, outgoing))

        self.outc = nn.Module()
        self.outc.conv = nn.Conv2d(32, 2, 1)

    def forward(self, mask, features):
        levels = [self.inc.conv(mask)]
        for index in range(1, 6):
            levels.append(getattr(self, f'down{index}').mpconv(levels[-1]))
        for index, feature in enumerate(features):
            level = levels[5 - index]
            projected = getattr(self, f'reduce_dim_{index}')(feature)
            projected = F.interpolate(projected, size=level.shape[-2:], mode='bilinear', align_corners=False)
            levels[5 - index] = torch.cat((level, projected), dim=1)
        value = levels[-1]
        for index, skip in enumerate(reversed(levels[:-1])):
            value = getattr(self, f'up{index}')(value, skip)
        return self.outc.conv(value)


def _expanded_box(observed):
    x, y, width, height = cv2.boundingRect(observed)
    size = max(sqrt(3 * width * height), 1.1 * width, 1.1 * height)
    return int(x + (width - size) / 2), int(y + (height - size) / 2), int(size), int(size)


def _crop_with_padding(value, box):
    x, y, width, height = box
    image_height, image_width = value.shape[-2:]
    left, top = max(0, x), max(0, y)
    right, bottom = min(image_width, x + width), min(image_height, y + height)
    crop = value[..., top:bottom, left:right]
    return F.pad(crop, (left - x, x + width - right, top - y, y + height - bottom))


class SDAmodalPredictor:
    """Predict a target-sized silhouette from isolated render RGB and coverage."""

    def __init__(self, checkpoint, *, device, dift_model='stabilityai/stable-diffusion-2-1', seed=0):
        self.checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        self.device = torch.device(device)
        self.dift_model = str(dift_model)
        self.seed = seed
        self.timestep = 181
        self.ensemble_size = 8
        self._network = self._dift = self._scheduler = self._prompt = None
        self._checkpoint_hash = None

    @property
    def metadata(self):
        if self._checkpoint_hash is None:
            self._checkpoint_hash = file_sha256(self.checkpoint)
        return dict(name='SDAmodal', checkpoint=str(self.checkpoint), checkpoint_sha256=self._checkpoint_hash,
                    dift_model=self.dift_model, dift_timestep=self.timestep,
                    dift_size=768, patch_size=512, feature_taps=[0, 1, 2, 3],
                    ensemble_size=self.ensemble_size, seed=self.seed)

    def _load_models(self):
        from diffusers import DDIMScheduler, StableDiffusionPipeline

        state = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        weights = state.get('state_dict', state)
        weights = {key.removeprefix('module.'): tensor for key, tensor in weights.items()}
        # Loading into a meta model avoids randomly initializing weights and consuming GEN3C's RNG.
        with torch.device('meta'):
            network = _SDAmodal()
        # Older batch norm checkpoints can omit this buffer.
        for key in network.state_dict():
            if key.endswith('.num_batches_tracked') and key not in weights:
                weights[key] = torch.zeros((), dtype=torch.long)
        network.load_state_dict(weights, strict=True, assign=True)
        del state, weights

        with torch.random.fork_rng(devices=[]):
            dift = StableDiffusionPipeline.from_pretrained(self.dift_model, safety_checker=None,
                                                           requires_safety_checker=False)
        scheduler = DDIMScheduler.from_config(dift.scheduler.config)
        dift.vae.decoder = None
        dift.to(self.device)
        prompt, _ = dift.encode_prompt('', self.device, 1, False)
        self._network, self._dift, self._scheduler, self._prompt = (
            network.eval().to(self.device), dift, scheduler, prompt)

    def _extract_features(self, image):
        """Average the four up-block outputs of a single noisy SD timestep."""
        if self._dift is None:
            self._load_models()
        dift = self._dift
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        distribution = dift.vae.encode(image).latent_dist
        timestep = torch.tensor([self.timestep], device=self.device, dtype=torch.long)
        features = [None] * 4

        def accumulate(index):
            def capture(_module, _inputs, output):
                if features[index] is None:
                    features[index] = output.detach().clone()
                else:
                    features[index].add_(output)
            return capture

        hooks = [block.register_forward_hook(accumulate(index)) for index, block in enumerate(dift.unet.up_blocks)]
        try:
            # Process the ensemble serially to bound feature and UNet activation memory.
            for _ in range(self.ensemble_size):
                latent = distribution.sample(generator=generator) * dift.vae.config.scaling_factor
                noise = torch.randn(latent.shape, dtype=latent.dtype, device=self.device, generator=generator)
                noisy = self._scheduler.add_noise(latent, noise, timestep)
                dift.unet(noisy, timestep, encoder_hidden_states=self._prompt)
        finally:
            for hook in hooks:
                hook.remove()
        return [feature.div_(self.ensemble_size) for feature in features]

    @torch.inference_mode()
    def predict(self, rgb, observed_coverage):
        """Accept normalized [3,H,W] RGB and boolean [H,W] coverage."""
        if not observed_coverage.any():
            return torch.zeros_like(observed_coverage, dtype=torch.bool)

        observed = observed_coverage.to(device='cpu', dtype=torch.uint8).numpy()
        height, width = observed.shape
        x, y, side, _ = box = _expanded_box(observed)
        rgb8 = ((rgb.detach().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        image = Image.fromarray(rgb8).resize((768, 768), Image.Resampling.BICUBIC)
        image = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(768, 768, 3)
        image = image.permute(2, 0, 1)[None].to(device=self.device, dtype=torch.float32) / 127.5 - 1
        features = self._extract_features(image)

        patches = []
        for feature, size in zip(features, (24, 48, 96, 96)):
            fh, fw = feature.shape[-2:]
            feature_box = int(x * fw / width), int(y * fh / height), int(side * fw / width), int(side * fh / height)
            if min(feature_box[2:]) == 0:
                # Sample just the target crop instead of allocating a full-resolution feature map.
                rows = torch.arange(max(0, y), min(height, y + side), device=feature.device, dtype=feature.dtype)
                cols = torch.arange(max(0, x), min(width, x + side), device=feature.device, dtype=feature.dtype)
                gy, gx = torch.meshgrid(2 * (rows + .5) / height - 1, 2 * (cols + .5) / width - 1,
                                        indexing='ij')
                crop = F.grid_sample(feature, torch.stack((gx, gy), dim=-1)[None],
                                     padding_mode='border', align_corners=False)
                crop = F.pad(crop, (max(0, -x), max(0, x + side - width),
                                    max(0, -y), max(0, y + side - height)))
            else:
                crop = _crop_with_padding(feature, feature_box)
            patches.append(F.interpolate(crop, size=(size, size), mode='bilinear', align_corners=False))

        observed_tensor = torch.from_numpy(observed).to(device=self.device, dtype=torch.float32)
        patch = _crop_with_padding(observed_tensor, box)[None, None]
        patch = F.interpolate(patch, size=(512, 512), mode='nearest')
        prediction = self._network(patch, patches).argmax(dim=1)[0].float().cpu().numpy()
        restored = cv2.resize(prediction, (side, side), interpolation=cv2.INTER_LINEAR) > 0.5
        full = _crop_with_padding(torch.from_numpy(restored), (-x, -y, width, height))
        return full.to(device=observed_coverage.device) | observed_coverage.bool()
