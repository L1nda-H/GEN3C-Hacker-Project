"""Foreground depth masking."""

import torch

from cosmos_predict1.diffusion.inference.composite_occlusion import foreground_missing_mask
from cosmos_predict1.diffusion.inference.ray_triangle_intersection_warp import mesh_foreground_mask


def test_foreground_mask_requires_a_nearer_mesh_and_environment_ownership():
    vertices = torch.tensor([[-1., -1., 2.], [1., -1., 2.], [0., 1., 2.]])
    faces = torch.tensor([[0, 1, 2]])
    poses = torch.eye(4).repeat(1, 4, 1, 1)
    intrinsics = torch.eye(3).repeat(1, 4, 1, 1)
    rendered = {
        'environment_winner': torch.tensor([True, True, True, False]).reshape(4, 1, 1),
        'depth': torch.tensor([3., 1.9, 2.01, 3.]).reshape(1, 4, 1, 1, 1),
    }

    class Composite:
        def render_foreground_mask(self, target_poses, target_intrinsics, environment_depth):
            return mesh_foreground_mask(vertices, faces, target_poses[0], target_intrinsics[0], environment_depth)

    missing = foreground_missing_mask(Composite(), poses, intrinsics, rendered, 0)
    assert missing.flatten().tolist() == [True, False, False, False]
