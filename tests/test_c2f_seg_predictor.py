"""C2F-Seg clip preprocessing and target-frame silhouette mapping."""

from unittest.mock import Mock

import torch

from cosmos_predict1.diffusion.inference.c2f_seg_predictor import C2FSegPredictor


def test_temporal_crops_restore_silhouettes_and_preserve_empty_frames(tmp_path, monkeypatch):
    for filename in ('c2f_seg_MOViD_A.pth', 'vqgan_MOViD_A.pth'):
        (tmp_path / filename).touch()
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'video_component.py').touch()
    monkeypatch.setenv('C2F_SEG_REPO', str(tmp_path))
    predictor = C2FSegPredictor(tmp_path, device='cpu')

    observed = torch.zeros((3, 8, 12), dtype=torch.bool)
    observed[0, 1:3, :2] = True
    observed[2, 3:7, 6:10] = True
    rgb = torch.full((3, 3, 8, 12), -1.)
    rgb[0, 0, 1:3, :2] = 1.
    rgb[2, 2, 3:7, 6:10] = 1.

    def predict_crops(images, masks):
        assert images.shape == (24, 3, 256, 256)
        assert masks.shape == (24, 1, 256, 256)
        assert images[0, 0].max() == 1 and not images[0, 1:].any()
        assert not images[1].any() and not masks[1].any()
        torch.testing.assert_close(images[3:], images[2].expand_as(images[3:]))
        torch.testing.assert_close(masks[3:], masks[2].expand_as(masks[3:]))
        assert not masks[0, :, :, 96:].any()
        return torch.ones_like(masks)

    predictor._infer = Mock(side_effect=predict_crops)
    silhouettes = predictor.predict_sequence(rgb, observed)
    expected = torch.zeros_like(observed)
    expected[0, :4, :3] = True
    expected[2, 1:, 4:] = True
    torch.testing.assert_close(silhouettes, expected)
    torch.testing.assert_close(predictor.predict_sequence(rgb[1:2], observed[1:2]), observed[1:2])
    predictor._infer.assert_called_once()
