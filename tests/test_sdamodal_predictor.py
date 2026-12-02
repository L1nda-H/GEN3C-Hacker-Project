"""SDAmodal geometry and network contracts without external checkpoints."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from cosmos_predict1.diffusion.inference.sdamodal_predictor import SDAmodalPredictor, _SDAmodal


def test_checkpoint_architecture_shapes():
    with torch.device('meta'):
        network = _SDAmodal().eval()
        mask = torch.empty(1, 1, 512, 512)
        features = [torch.empty(1, channels, size, size)
                    for channels, size in zip((1280, 1280, 640, 320), (24, 48, 96, 96))]
        assert network(mask, features).shape == (1, 2, 512, 512)


def test_empty_mask_skips_loading_and_edge_patch_restores_target_coordinates():
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / 'checkpoint.pt'
        checkpoint.touch()
        predictor = SDAmodalPredictor(checkpoint, device='cpu')
        observed = torch.zeros((7, 13), dtype=torch.bool)
        rgb = torch.zeros((3, *observed.shape))
        with patch.object(predictor, '_load_models') as load:
            assert torch.equal(predictor.predict(rgb, observed), observed)
            load.assert_not_called()

        observed[:2, :2] = True
        predictor._network = lambda mask, _: torch.cat((torch.zeros_like(mask), torch.ones_like(mask)), dim=1)
        features = [torch.zeros((1, 1, 2, 2))] * 4
        with patch.object(predictor, '_extract_features', return_value=features):
            result = predictor.predict(rgb, observed)
        assert result.dtype == torch.bool
        expected = torch.zeros_like(observed)
        expected[:3, :3] = True
        assert torch.equal(result, expected)
