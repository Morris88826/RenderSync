"""Reference avatar: tracked reference image .pt -> renderer inputs.

The .pt (from the tracker) holds: image [3, 512, 512] in [0, 1], transform_matrix [3, 4],
shapecode [300], expcode [100], posecode [6], eyecode [6].
"""
import os

import numpy as np
import torch
import torchvision

FOCAL_LENGTH = 12.0
DINO_SIZE = 518          # DINOv2 input resolution
PLANE_SIZE = 296         # resolution of the image-plane Gaussians


def build_points_planes(plane_size: int, transform: torch.Tensor, focal_length: float = FOCAL_LENGTH) -> dict:
    """Points of a camera-facing plane through the head centre, one per plane pixel (where the plane Gaussians sit)."""
    x, y = torch.meshgrid(
        torch.linspace(1, -1, plane_size, dtype=torch.float32),
        torch.linspace(1, -1, plane_size, dtype=torch.float32),
        indexing="xy",
    )
    R, T = transform[:3, :3], transform[:3, 3:]
    cam_dirs = torch.tensor([[0., 0., 1.]], dtype=torch.float32)
    ray_dirs = torch.nn.functional.pad(torch.stack([x / focal_length, y / focal_length], dim=-1), (0, 1), value=1.0)
    cam_dirs = torch.matmul(R, cam_dirs.reshape(-1, 3)[:, :, None])[..., 0]
    ray_dirs = torch.matmul(R, ray_dirs.reshape(-1, 3)[:, :, None])[..., 0]
    origins = (-torch.matmul(R, T)[..., 0]).broadcast_to(ray_dirs.shape).squeeze()
    distance = ((origins[0] * cam_dirs[0]).sum()).abs()
    return {"plane_points": origins + distance * ray_dirs, "plane_dirs": cam_dirs[0]}


def load_reference(path: str):
    """-> f_image [3, 518, 518], f_planes {plane_points [P, 3], plane_dirs [3]}, flame [412]."""
    data = torch.load(path, weights_only=False)
    image = data["image"].clone().detach().float()
    transform = data["transform_matrix"].clone().detach().float()
    flame = torch.tensor(np.concatenate([data["shapecode"], data["expcode"], data["posecode"], data["eyecode"]], axis=0))
    f_image = torchvision.transforms.functional.resize(image, (DINO_SIZE, DINO_SIZE), antialias=True)
    return f_image, build_points_planes(PLANE_SIZE, transform), flame


def reference_path_for(audio_path: str) -> str:
    """<root>/videos/<subject>/<clip>/audio.wav -> <root>/images/<subject>/<clip>.pt"""
    clip_dir = os.path.dirname(audio_path)
    subject_dir = os.path.dirname(clip_dir)
    root = os.path.dirname(os.path.dirname(subject_dir))
    return os.path.join(root, "images", os.path.basename(subject_dir), os.path.basename(clip_dir) + ".pt")
