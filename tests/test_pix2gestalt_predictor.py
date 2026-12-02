"""Exercise the pix2gestalt worker and mask mapping without real weights."""

from contextlib import closing
import sys

import torch

from cosmos_predict1.diffusion.inference.pix2gestalt_predictor import Pix2GestaltPredictor
from scripts.composite_examples.occlusion import mask_arguments


def test_worker_reuses_model_and_maps_mask_to_target_coordinates(tmp_path, monkeypatch):
    upstream = tmp_path / 'pix2gestalt'
    config = upstream / 'configs' / 'sd-finetune-pix2gestalt-c_concat-256.yaml'
    config.parent.mkdir(parents=True)
    config.touch()
    checkpoint = tmp_path / 'model.ckpt'
    checkpoint.touch()
    (upstream / 'omegaconf.py').write_text('class OmegaConf:\n    load = staticmethod(lambda path: path)\n')
    (upstream / 'inference.py').write_text("""
from pathlib import Path
import numpy as np
import torch

torch.cuda.set_device = lambda device: None
torch.cuda.empty_cache = lambda: None

class Model:
    def to(self, device):
        assert device == 'cuda:0'
        return self

def load_model_from_config(config, checkpoint, device):
    assert Path(config).is_file() and Path(checkpoint).is_file() and device == 'cpu'
    Path('model_loaded').touch(exist_ok=False)
    print('model startup log')
    return Model()

def run_pix2gestalt(model, device, image, visible, *, scale, n_samples, ddim_steps):
    assert device == 'cuda:0' and scale == 2 and n_samples == 1 and ddim_steps == 50
    assert torch.initial_seed() == 7
    assert image.dtype == visible.dtype == np.uint8
    assert np.all(image[0, 0] == 255)
    assert np.all(visible[64:192, 64:192] == 255)
    assert np.all(visible[:64] == 0)
    completed = np.full_like(image, 255)
    if image[128, 128, 0] == 255:
        completed[64:192, 64:224] = 0
        completed[:32, 224:] = 0
    print('sampling log')
    return [completed]
""")
    monkeypatch.setenv('PIX2GESTALT_REPO', str(tmp_path))
    monkeypatch.setenv('PIX2GESTALT_PYTHON', sys.executable)
    monkeypatch.setenv('PIX2GESTALT_CHECKPOINT', str(checkpoint))

    observed = torch.zeros(10, 10, dtype=torch.bool)
    observed[2:6, :4] = True
    rgb = torch.full((3, 10, 10), -1.)
    rgb[0, observed] = 1.
    expected = observed.clone()
    expected[2:6, 4] = True

    assert mask_arguments() == ['--filter_points_threshold', '1.0', '--pix2gestalt_checkpoint', str(checkpoint)]
    assert '--pix2gestalt_checkpoint' not in mask_arguments(outline_fill=True)
    with closing(Pix2GestaltPredictor(checkpoint, device='cuda:0', seed=7)) as predictor:
        assert not predictor.predict(rgb, torch.zeros_like(observed)).any()
        assert not (upstream / 'model_loaded').exists()
        torch.testing.assert_close(predictor.predict(rgb, observed), expected)
        torch.testing.assert_close(predictor.predict(-rgb, observed), observed)
