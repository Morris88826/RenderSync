"""Frozen 3D Gaussian head renderer (GAGAvatar) used by AVSM training. Gradients flow to the FLAME motion.

Loaded from checkpoints/renderer/ (GAGAvatar weights incl. DINOv2, without the training-only perceptual loss) and
checkpoints/flame/FLAME_with_eye.pt.
"""
from __future__ import annotations

import json
import math
import os

import torch
import torch.nn as nn
from safetensors.torch import load_file

from third_party.gagavatar.flame_model import FLAMEModel
from third_party.gagavatar.gs_generators import ConvGSGenerator, LinearGSGenerator
from third_party.gagavatar.modules import DINOBase, StyleUNet
from third_party.gagavatar.utils_renderer import build_camera_matrices, render_gaussian
from third_party.pytorch3d.harmonic_embedding import HarmonicEmbedding


class GSRenderer(nn.Module):
    def __init__(self, flame_path: str, img_size: int = 512, super_resolution: bool = True, **_unused):
        super().__init__()
        self.flame_model = FLAMEModel(n_shape=300, n_exp=100, scale=5.0, no_lmks=True, model_path=flame_path)
        self.base_model = DINOBase(output_dim=256)
        self.head_base = nn.Parameter(torch.randn(5023, 256))           # canonical per-vertex embeddings
        n_harmonic_dir = 4
        dir_dim = n_harmonic_dir * 2 * 3 + 3
        self.harmo_encoder = HarmonicEmbedding(n_harmonic_dir)
        self.gs_generator_g = LinearGSGenerator(in_dim=1024, dir_dim=dir_dim)    # Gaussians on FLAME vertices
        self.gs_generator_l0 = ConvGSGenerator(in_dim=256, dir_dim=dir_dim)      # Gaussians on image planes
        self.gs_generator_l1 = ConvGSGenerator(in_dim=256, dir_dim=dir_dim)
        self.cam_params = {"focal_x": 12.0, "focal_y": 12.0, "size": [img_size, img_size]}
        self.upsampler = StyleUNet(in_size=img_size, in_dim=32, out_dim=3, out_size=img_size) if super_resolution else None

    @classmethod
    def from_pretrained(cls, path: str, flame_path: str) -> "GSRenderer":
        """path: checkpoints/renderer. The renderer is frozen."""
        with open(os.path.join(path, "config.json")) as f:
            r = cls(flame_path=flame_path, **json.load(f))
        missing, unexpected = r.load_state_dict(load_file(os.path.join(path, "model.safetensors")), strict=False)
        missing = [k for k in missing if not k.startswith("flame_model.")]     # FLAME buffers come from flame_path
        if missing or unexpected:
            raise RuntimeError(f"renderer weights do not match: missing={missing} unexpected={unexpected}")
        r.requires_grad_(False)
        return r.eval()

    def train(self, mode: bool = True):
        return super().train(False)    # always frozen

    @torch.no_grad()
    def set_avatar(self, f_image: torch.Tensor, f_planes: dict):
        """Builds each avatar's canonical Gaussians from its reference image.
        f_image [B, 3, 518, 518], f_planes {'plane_points': [B, N, 3], 'plane_dirs': [B, 3]}."""
        output_size = int(math.sqrt(f_planes["plane_points"].shape[1]))
        f_feat0, f_feat1 = self.base_model(f_image, output_size=output_size)
        plane_direnc = self.harmo_encoder(f_planes["plane_dirs"])
        self.gs_params_g = self.gs_generator_g(
            torch.cat([self.head_base[None].expand(f_image.shape[0], -1, -1), f_feat1[:, None].expand(-1, 5023, -1)], dim=-1),
            plane_direnc,
        )
        gs_l0 = self.gs_generator_l0(f_feat0, plane_direnc)
        gs_l1 = self.gs_generator_l1(f_feat0, plane_direnc)
        gs_l0["xyz"] = f_planes["plane_points"] + gs_l0["positions"] * f_planes["plane_dirs"][:, None]
        gs_l1["xyz"] = f_planes["plane_points"] + -1 * gs_l1["positions"] * f_planes["plane_dirs"][:, None]
        self.gs_params_l0, self.gs_params_l1 = gs_l0, gs_l1

    def forward(self, flame_param: torch.Tensor, transform: torch.Tensor):
        """flame_param [B, T, 412] = shape(300) | expr(100) | pose(6) | eyes(6); transform [B, T, 3, 4] camera.
        Returns images [B, T, 3, H, W] (RGB in [0, 1]) and the Gaussians of each frame (for render_alpha)."""
        T = flame_param.shape[1]
        images, gaussians = [], []
        for t in range(T):
            verts = self.flame_model(
                shape_params=flame_param[:, t, :300], pose_params=flame_param[:, t, 400:406],
                expression_params=flame_param[:, t, 300:400], eye_pose_params=flame_param[:, t, 406:],
            )
            gs_g = {k: v.clone() for k, v in self.gs_params_g.items()}
            gs_g["xyz"] = verts                                       # Gaussians follow the FLAME-deformed vertices
            gs = {k: torch.cat([gs_g[k], self.gs_params_l0[k], self.gs_params_l1[k]], dim=1) for k in gs_g}
            img = render_gaussian(gs_params=gs, cam_matrix=transform[:, t], cam_params=self.cam_params)["images"]
            if self.upsampler is not None:
                img = self.upsampler(img)
            images.append(img[:, :3].clamp(0, 1))
            gaussians.append(gs)
        return torch.stack(images, dim=1), gaussians

    def project(self, points: torch.Tensor, transform: torch.Tensor, size) -> torch.Tensor:
        """points [B, N, 3] (renderer space, e.g. Gaussian xyz), transform [B, 3, 4] -> pixel (x, y) [B, N, 2] in an
        image of `size` (H, W), with the camera model of the rasteriser."""
        _, proj, _ = build_camera_matrices(transform, self.cam_params["focal_x"], self.cam_params["focal_y"])
        p = torch.cat([points, torch.ones_like(points[..., :1])], dim=-1) @ proj          # row-vector convention
        ndc = p[..., :2] / p[..., 3:4].clamp(min=1e-6)
        H, W = size
        return torch.stack([((ndc[..., 0] + 1) * W - 1) * 0.5, ((ndc[..., 1] + 1) * H - 1) * 0.5], dim=-1)

    @torch.no_grad()
    def render_alpha(self, gaussians: list, transform: torch.Tensor, size) -> torch.Tensor:
        """Avatar coverage [B, T, 1, H, W] in [0, 1]: the same Gaussians rasterised in white."""
        alphas = []
        for t, gs in enumerate(gaussians):
            gs = {**gs, "colors": torch.ones_like(gs["colors"])}
            a = render_gaussian(gs, cam_matrix=transform[:, t], cam_params=self.cam_params)["images"]
            alphas.append(a[:, :1].clamp(0, 1))
        alpha = torch.stack(alphas, dim=1)
        if alpha.shape[-2:] != tuple(size):
            alpha = nn.functional.interpolate(alpha.flatten(0, 1), size=size, mode="bilinear").unflatten(0, alpha.shape[:2])
        return alpha
