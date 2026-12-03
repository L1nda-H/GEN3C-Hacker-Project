"""Contracts for SV3D frame ordering and target-frame silhouettes."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import torch

from cosmos_predict1.diffusion.inference.composite_occlusion import predict_missing_masks, SV3DMaskPredictor
from cosmos_predict1.diffusion.inference.instance_segmentation import file_sha256
from scripts.composite_examples import sv3d, sv3d_worker


def test_object_relative_angles_ignore_camera_heading():
    pose = np.eye(4)
    pose[:3, 3] = [0., 0., -5.]
    rear_rotation = np.diag([-1, 1, -1])
    turned = pose.copy()
    turned[:3, :3] = rear_rotation
    turned[:3, 3] = rear_rotation @ pose[:3, 3]
    np.testing.assert_allclose(sv3d.camera_centers(pose), sv3d.camera_centers(turned))
    az, el, ref = sv3d.view_angles(np.zeros(3), np.array([0., 0., 4.]),
                                  np.array([[-4., -4., 0.], [0., 0., -4.]]), np.array([0., -1., 0.]))
    np.testing.assert_allclose(az, [90, 180])
    np.testing.assert_allclose(el, [45, 0])
    assert ref == 0


def test_six_batches_restore_frame_order_and_resume(tmp_path, monkeypatch):
    azimuth = np.linspace(6, 124, 121)
    elevation = np.linspace(12, -5, 121)
    clips = sv3d.make_clips(azimuth, elevation, -0.3, direction=-1)
    assert len(clips) == 6
    for clip in clips:
        assert len(clip) == 21
        assert clip[-1] == dict(frame=None, azimuth=0., elevation=-0.3)
        assert list(entry['azimuth'] for entry in clip[:-1]) == sorted(entry['azimuth'] for entry in clip[:-1])
        for entry in clip[:-1]:
            assert entry['azimuth'] == (-azimuth[entry['frame']]) % 360
            assert entry['elevation'] == elevation[entry['frame']]
    frames = [entry['frame'] for clip in clips for entry in clip[:-1]]
    assert sorted(frames) == list(range(1, 121))

    def synthesize(_reference, pending, *_):
        for clip in pending:
            yield np.stack([np.full((2, 2, 3), entry['frame'], dtype=np.uint8) for entry in clip[:-1]])

    fake_synthesis = Mock(side_effect=synthesize)
    monkeypatch.setattr(sv3d_worker, 'synthesize', fake_synthesis)
    segmentation = Mock(side_effect=lambda rgb, **_: rgb.convert('L'))
    monkeypatch.setitem(sys.modules, 'rembg', SimpleNamespace(new_session=Mock(), remove=segmentation))
    (tmp_path / 'plan.json').write_text(json.dumps(dict(clips=clips, steps=1, seed=1, segment_model='u2net')))
    Image.new('RGB', (2, 2)).save(tmp_path / 'reference.png')
    args = SimpleNamespace(output_dir=tmp_path, repo=None, checkpoint=None, decode_frames=1, device='cpu')
    sv3d_worker.run(args)
    sv3d_worker.run(args)
    fake_synthesis.assert_called_once()
    assert segmentation.call_count == 120
    for frame in frames:
        assert Image.open(tmp_path / 'raw' / f'{frame:06d}.png').getpixel((0, 0)) == (frame,) * 3


def test_alignment_can_expand_past_sparse_observation():
    rgb = np.zeros((40, 40, 3), dtype=np.uint8)
    alpha = np.zeros((40, 40), dtype=np.uint8)
    alpha[10:30, 10:30] = 255
    alpha[0:2, 0:2] = 255
    observed = np.zeros((64, 64), dtype=bool)
    observed[30:34, 30:34] = True
    image, silhouette, affine = sv3d.align_view(rgb, alpha, observed, np.array([31.5, 31.5]), np.eye(2))
    assert image.shape == (64, 64, 4)
    assert silhouette.sum() == 400
    assert (silhouette & observed).sum() == 16
    np.testing.assert_allclose(affine[:, 2], [12, 12])


def test_saved_silhouette_applies_in_frame_without_observed_pixels(tmp_path):
    labels = tmp_path / 'labels.json'
    labels.write_text('{}')
    source = SimpleNamespace(source_id='object', labels_path=labels)
    scene = SimpleNamespace(sources=[source], to_dict=lambda: {})
    (tmp_path / 'plan.json').write_text(json.dumps(dict(
        scene={}, source='object', instance=1, labels_sha256=file_sha256(labels),
    )))
    settings = dict(backface_culling=True, filter_points_threshold=1.0)
    (tmp_path / 'alignment.json').write_text(json.dumps(settings))
    (tmp_path / 'aligned').mkdir()
    np.savez(tmp_path / 'aligned' / '000001_object.npz', silhouette=np.ones((2, 2), dtype=bool))
    predictor = SV3DMaskPredictor(tmp_path, scene, **settings)
    composite = SimpleNamespace(
        image_size=(2, 2), iter_object_renders=lambda *_: iter([
            ('object', 1, 1, torch.zeros(1, 3, 2, 2), torch.zeros(1, 2, 2)),
        ]),
    )
    missing, _ = predict_missing_masks(composite, torch.eye(4)[None, None], None, 1, predictor, {})
    assert missing.all()
