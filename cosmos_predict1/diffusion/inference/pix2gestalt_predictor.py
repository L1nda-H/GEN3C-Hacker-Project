"""Predict amodal masks with the upstream pix2gestalt inference environment."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout

import cv2
import numpy as np
import torch


_SIZE = 256
_CONFIG = 'configs/sd-finetune-pix2gestalt-c_concat-256.yaml'


class Pix2GestaltPredictor:
    """Complete isolated cache renders using their coverage as the visible mask."""

    def __init__(self, checkpoint, *, device, seed=0, steps=50):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        upstream = Path(os.environ.get('PIX2GESTALT_REPO', 'checkpoints/pix2gestalt')).expanduser().resolve()
        self.upstream = upstream / 'pix2gestalt'
        self.python = shutil.which(os.path.expanduser(os.environ.get('PIX2GESTALT_PYTHON', sys.executable)))
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f'Missing {self.checkpoint}; see docs/PIX2GESTALT_INTEGRATION.md')
        if not (self.upstream / 'inference.py').is_file() or not (self.upstream / _CONFIG).is_file():
            raise FileNotFoundError(f'Set PIX2GESTALT_REPO to the upstream checkout; looked in {upstream}')
        if self.python is None:
            raise FileNotFoundError('PIX2GESTALT_PYTHON must point to an executable Python interpreter')
        if not 0 <= seed < 2**32:
            raise ValueError('pix2gestalt seed must be in [0, 2**32)')
        if not 1 <= steps <= 200 or 1000 % steps:
            raise ValueError('pix2gestalt steps must divide 1000 and be in [1, 200]')
        self.device = torch.device(device)
        self.seed = seed
        self.steps = steps
        self._process = None

    @property
    def metadata(self):
        return dict(name='pix2gestalt', checkpoint=str(self.checkpoint), steps=self.steps, seed=self.seed,
                    guidance_scale=2.0, background_threshold=250)

    def close(self):
        if self._process is None:
            return
        process, self._process = self._process, None
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()

    def _complete(self, image, visible):
        if self._process is None:
            device = self.device
            if device.type != 'cuda':
                raise ValueError('Upstream pix2gestalt inference requires CUDA')
            if device.index is None:
                device = torch.device('cuda', torch.cuda.current_device())
            self._process = subprocess.Popen(
                [self.python, str(Path(__file__).resolve()), str(self.upstream), str(self.checkpoint),
                 str(device), str(self.seed), str(self.steps)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=self.upstream,
            )
        error_message = 'pix2gestalt worker failed; see its stderr and docs/PIX2GESTALT_INTEGRATION.md'
        try:
            self._process.stdin.write(image.tobytes() + visible.tobytes())
            self._process.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError(error_message) from exc
        output = self._process.stdout.read(_SIZE * _SIZE * 3)
        if len(output) != _SIZE * _SIZE * 3:
            raise RuntimeError(error_message)
        return np.frombuffer(output, dtype=np.uint8).reshape(_SIZE, _SIZE, 3)

    def predict(self, rgb, observed_coverage):
        observed = observed_coverage.cpu().numpy().astype(bool)
        rows, cols = np.where(observed)
        if not rows.size:
            return observed_coverage.bool()

        # Leave room to expand beyond the visible silhouette and keep that crop's aspect ratio.
        h, w = observed.shape
        side = 2 * max(rows[-1] - rows[0] + 1, cols.max() - cols.min() + 1)
        y = (int(rows[0]) + int(rows[-1]) + 1 - side) // 2
        x = (int(cols.min()) + int(cols.max()) + 1 - side) // 2
        top, bottom = max(0, y), min(h, y + side)
        left, right = max(0, x), min(w, x + side)
        crop = np.s_[top - y:bottom - y, left - x:right - x]
        observed_region = observed[top:bottom, left:right]
        visible = np.zeros((side, side), dtype=np.uint8)
        visible[crop] = observed_region.astype(np.uint8) * 255
        image = np.full((side, side, 3), 255, dtype=np.uint8)
        colors = rgb[:, top:bottom, left:right].detach().float().cpu().permute(1, 2, 0).numpy()
        image[crop][observed_region] = ((np.clip(colors[observed_region], -1, 1) + 1) * 127.5).round()
        completed = self._complete(
            cv2.resize(image, (_SIZE, _SIZE), interpolation=cv2.INTER_AREA),
            cv2.resize(visible, (_SIZE, _SIZE), interpolation=cv2.INTER_NEAREST_EXACT),
        )

        # Upstream evaluates white-background completions by grayscale thresholding.
        predicted = (cv2.cvtColor(completed, cv2.COLOR_RGB2GRAY) <= 250).astype(np.uint8)
        predicted = cv2.resize(predicted, (side, side), interpolation=cv2.INTER_NEAREST_EXACT)[crop].astype(bool)
        # Discard separate predictions that have no support in the observed object.
        _, labels = cv2.connectedComponents(predicted.astype(np.uint8))
        supported = np.unique(labels[observed_region & predicted])
        observed[top:bottom, left:right] |= np.isin(labels, supported)
        return torch.from_numpy(observed).to(device=observed_coverage.device)


def _worker(upstream, checkpoint, device, seed, steps):
    """Read fixed-size RGB and mask pairs and return RGB completions."""
    sys.path.insert(0, upstream)
    source, destination = sys.stdin.buffer, sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        from inference import load_model_from_config, run_pix2gestalt
        from omegaconf import OmegaConf

        torch.cuda.set_device(device)
        # The checkpoint also contains training state. Keep that off the GPU.
        model = load_model_from_config(OmegaConf.load(_CONFIG), checkpoint, 'cpu').to(device)

    request_size = _SIZE * _SIZE * 4
    with open(os.devnull, 'w') as quiet:
        while data := source.read(request_size):
            if len(data) != request_size:
                raise ValueError('Incomplete pix2gestalt input frame')
            image_size = _SIZE * _SIZE * 3
            image = np.frombuffer(data[:image_size], dtype=np.uint8).reshape(_SIZE, _SIZE, 3).copy()
            visible = np.frombuffer(data[image_size:], dtype=np.uint8).reshape(_SIZE, _SIZE)
            visible_rgb = np.repeat(visible[..., None], 3, axis=-1)
            torch.manual_seed(int(seed))
            with redirect_stdout(quiet), redirect_stderr(quiet):
                completed, = run_pix2gestalt(model, device, image, visible_rgb, scale=2.0,
                                             n_samples=1, ddim_steps=int(steps))
            torch.cuda.empty_cache()
            destination.write(completed.tobytes())
            destination.flush()


if __name__ == '__main__':
    _worker(*sys.argv[1:])
