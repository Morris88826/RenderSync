"""Stage 2: AVSM training through the frozen renderer.

    m = SA2F(audio)                          frozen
    m_refined = m + AVSM(m, audio)           trained, uses the past 200 ms of audio
    images = Renderer(m_refined)             frozen, reference avatar and GT camera

    loss = sync_loss * (1 - SyncNet(images, audio))
         + mask_loss * masked MSE to the GT frames
         + eye_reg   * squared eye / brow vertex displacement from SA2F (mm^2)
         + bias_reg  * squared mean vertex displacement over the segment (mm^2)

FLAME expression is global, so a mouth correction also moves the eyes; eye_reg keeps them close to SA2F.

Experimental options, off by default and not used in the paper:
    mouth_mask_radius   compute the pixel loss only around the mouth
    avsm_args.eye_null  project the correction off the eye / brow region (replaces eye_reg)
    lambdas.bias_reg    penalise a correction that is constant over the segment

With SA2F output delay d, output frame t corresponds to GT frame t - d. Checkpoints only hold the trained weights.
For the ablations see configs/ablation/.
"""
from __future__ import annotations

import warnings
from typing import Any

import cv2
import numpy as np
import pytorch_lightning as pl
import torch
from torch.nn import functional as F
from torchmetrics import MeanMetric, MinMetric

from ..models.avsm import AVSMRefiner
from ..models.renderer import GSRenderer
from ..models.syncnet import SYNCNET_T, SyncNetExpert
from .sa2f import load_sa2f

EYE_LANDMARKS = list(range(17, 27)) + list(range(36, 48))     # brows and eyes
FLAME_EYEBALL_START = 3931                                     # vertices from here on are the eyeballs
MOUTH_LANDMARKS = list(range(48, 68))                          # lips
LID_PAIRS = [(37, 41), (38, 40), (43, 47), (44, 46)]           # upper / lower eyelid


def _flame_landmark_data(flame_path: str):
    f = torch.load(flame_path, map_location="cpu", weights_only=False)
    fm, lm = f["flame_model"], f["lmk_embeddings"]
    faces = torch.as_tensor(fm["f"]).long()
    fi = torch.as_tensor(lm["full_lmk_faces_idx"])[0].long()
    bc = torch.as_tensor(lm["full_lmk_bary_coords"])[0].float()
    return fm, faces, fi, bc


def region_near_landmarks(flame_path: str, landmarks: list, radius: float) -> torch.Tensor:
    """Mask [5023] of template vertices within `radius` (m) of the given landmarks, without the eyeballs."""
    fm, faces, fi, bc = _flame_landmark_data(flame_path)
    v = torch.as_tensor(fm["v_template"]).float()
    lmk = (v[faces[fi[landmarks]]] * bc[landmarks, :, None]).sum(1)
    return (torch.cdist(v, lmk).min(1).values < radius) & (torch.arange(len(v)) < FLAME_EYEBALL_START)


def eye_region_gram(flame_path: str, radius: float = 0.015) -> torch.Tensor:
    """G [100, 100] such that d^T G d is the mean squared eye / brow displacement (mm^2) for an expression
    offset d."""
    fm = _flame_landmark_data(flame_path)[0]
    region = region_near_landmarks(flame_path, EYE_LANDMARKS, radius)
    e = torch.as_tensor(fm["shapedirs"])[region, :, 300:400].float() * 1000.0     # mm
    return torch.einsum("vck,vcl->kl", e, e) / int(region.sum())


def eye_null_projector(flame_path: str, radius: float = 0.02, tol: float = 1e-3) -> tuple[torch.Tensor, int]:
    """Projector P [100, 100] onto the expression directions that barely move the eye / brow region
    (eigenvalue of eye_region_gram < tol x the largest), and how many directions are kept."""
    ev, U = torch.linalg.eigh(eye_region_gram(flame_path, radius).double())     # ascending
    keep = ev < ev.max() * tol
    return (U[:, keep] @ U[:, keep].T).float(), int(keep.sum())


class AVSMModule(pl.LightningModule):
    def __init__(
        self,
        sa2f_ckpt: str,                         # trained SA2F
        renderer: str,                          # checkpoints/renderer
        flame: str,                             # checkpoints/flame/FLAME_with_eye.pt
        syncnet_ckpt: str | None,               # None: no sync loss
        s3fd: str,                              # face detector for SyncNet
        avsm_args: dict | None = None,          # AVSMRefiner arguments
        lambdas: dict | None = None,            # loss weights
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-2,
        detector_batch_size: int = 32,
        use_refiner: bool = True,
        finetune_sa2f: bool = False,
        mask_reduction: str = "alpha_mean",     # "alpha_mean" (avatar pixels) or "mean" (all pixels)
        eye_radius: float = 0.015,              # eye region for eye_reg (m)
        eye_null_radius: float = 0.02,          # eye region for eye_null (m)
        eye_null_tol: float = 1e-3,             # see eye_null_projector
        mouth_mask_radius: float | None = None, # mouth region for the pixel loss (m), None: whole avatar
        mouth_mask_dilate: int = 15,            # soft edge of the mouth mask (px)
    ):
        super().__init__()
        assert mask_reduction in ("alpha_mean", "mean"), mask_reduction
        assert use_refiner or finetune_sa2f, "nothing to train: set use_refiner and/or finetune_sa2f"
        self.save_hyperparameters()
        self.strict_loading = False             # checkpoints hold only the trained weights
        self.lambdas = {"sync_loss": 1.0, "mask_loss": 1.0, "delta_reg": 0.0, "eye_reg": 0.0, "bias_reg": 0.0,
                        **(lambdas or {})}

        self.encoder, self.sa2f, self.output_delay = load_sa2f(sa2f_ckpt)
        self.sa2f_ref = None
        if finetune_sa2f:      # ablation: train SA2F instead of AVSM
            self.sa2f.requires_grad_(True)
            self.sa2f_ref = load_sa2f(sa2f_ckpt)[1].requires_grad_(False)   # original SA2F, for eye_reg
        self.register_buffer("eye_gram", eye_region_gram(flame, eye_radius), persistent=False)
        self.renderer = GSRenderer.from_pretrained(renderer, flame)
        if syncnet_ckpt is None:
            warnings.warn("AVSMModule: syncnet_ckpt is None -> no sync loss")
            self.expert = None
        else:
            self.expert = SyncNetExpert(syncnet_ckpt, s3fd, detector_batch_size=detector_batch_size)
        self.refiner = AVSMRefiner(**(avsm_args or {})) if use_refiner else None
        if self.refiner is not None and self.refiner.eye_null:
            proj, n_keep = eye_null_projector(flame, eye_null_radius, eye_null_tol)
            self.refiner.set_eye_projector(proj)
            print(f"[AVSMModule] eye_null: correcting {n_keep} / 100 expression directions")
        if mouth_mask_radius is not None:
            w = region_near_landmarks(flame, MOUTH_LANDMARKS, mouth_mask_radius).float()
            self.register_buffer("mouth_vertex_weight", w, persistent=False)
        _, faces, fi, bc = _flame_landmark_data(flame)
        self.register_buffer("lmk_faces", faces[fi], persistent=False)       # [68, 3] vertex ids
        self.register_buffer("lmk_bary", bc, persistent=False)               # [68, 3]
        self.trained_prefixes = (("refiner.",) if use_refiner else ()) + (("sa2f.",) if finetune_sa2f else ())

        self.val_loss = MeanMetric()
        self.val_loss_best = MinMetric()

    def train(self, mode: bool = True):
        super().train(mode)
        self.sa2f.train(mode and self.hparams.finetune_sa2f)    # eval mode when frozen
        if self.sa2f_ref is not None:
            self.sa2f_ref.eval()
        return self

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        sd = checkpoint["state_dict"]
        for k in [k for k in sd if not k.startswith(self.trained_prefixes)]:
            del sd[k]

    def configure_optimizers(self):
        return torch.optim.AdamW([p for p in self.parameters() if p.requires_grad],
                                 lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay)

    def motion(self, audio: torch.Tensor):
        """audio [B, S] -> content [B, 512, T50], coarse and refined motion [B, F, 112]."""
        content = self.encoder(audio.unsqueeze(1))
        with torch.set_grad_enabled(self.hparams.finetune_sa2f and torch.is_grad_enabled()):
            coarse = self.sa2f(content)
        refined = self.refiner(coarse, content) if self.refiner is not None else coarse
        if self.sa2f_ref is not None:     # compare with the original SA2F
            with torch.no_grad():
                coarse = self.sa2f_ref(content)
        return content, coarse, refined

    def window(self, x: torch.Tensor, start: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Per-sample 5-frame window of x [B, F, ...], from start[b] + offset."""
        idx = start[:, None] + offset + torch.arange(SYNCNET_T, device=x.device)[None]
        assert int(idx.max()) < x.shape[1], "sync window past the end: set data right_margin_frames >= output_delay"
        return x[torch.arange(x.shape[0], device=x.device)[:, None], idx]

    @torch.no_grad()
    def mouth_weight(self, gaussians: list, camera: torch.Tensor, size) -> torch.Tensor:
        """Soft mask [B, 5, 1, H, W] of the mouth region: convex hull of the projected mouth vertices.

        Rendering only the mouth Gaussians does not work, since most of the skin comes from the image-plane ones."""
        H, W = size
        region = self.mouth_vertex_weight > 0
        masks = []
        for t, gs in enumerate(gaussians):
            px = self.renderer.project(gs["xyz"][:, :region.shape[0]][:, region], camera[:, t], size)   # [B, N, 2]
            for pts in px.round().int().cpu().numpy():
                m = np.zeros((H, W), np.float32)
                cv2.fillConvexPoly(m, cv2.convexHull(pts), 1.0)
                masks.append(torch.from_numpy(m))
        w = torch.stack(masks).to(camera.device).view(len(gaussians), -1, 1, H, W).transpose(0, 1)    # [B, T, 1, H, W]
        k = 2 * self.hparams.mouth_mask_dilate + 1
        w = F.avg_pool2d(w.flatten(0, 1), k, stride=1, padding=k // 2, count_include_pad=False)     # soft edge
        return w.unflatten(0, camera.shape[:2]).clamp(0, 1)

    def render(self, batch: dict, motion: torch.Tensor, camera: torch.Tensor):
        """motion [B, 5, 112], camera [B, 5, 3, 4] -> images [B, 5, 3, H, W], alpha [B, 5, 1, H, W], Gaussians."""
        self.renderer.set_avatar(batch["f_image"], {"plane_points": batch["plane_points"], "plane_dirs": batch["plane_dirs"]})
        shape = batch["shape"][:, None].expand(-1, motion.shape[1], -1)
        images, gaussians = self.renderer(torch.cat([shape, motion], dim=-1), camera)
        return images, self.renderer.render_alpha(gaussians, camera, images.shape[-2:]), gaussians

    def vertices(self, batch: dict, motion: torch.Tensor) -> torch.Tensor:
        """motion [B, F, 112] -> FLAME vertices [B, F, 5023, 3] in mm."""
        B, Fr = motion.shape[:2]
        m = motion.reshape(B * Fr, -1)
        shape = batch["shape"][:, None].expand(-1, Fr, -1).reshape(B * Fr, -1)
        fl = self.renderer.flame_model
        v = fl(shape_params=shape, expression_params=m[:, :100], pose_params=m[:, 100:106], eye_pose_params=m[:, 106:])
        return (v * (1000.0 / fl.scale)).reshape(B, Fr, -1, 3)

    def geometry_terms(self, batch: dict, coarse: torch.Tensor, refined: torch.Tensor) -> dict:
        """bias_reg loss and eyelid opening, refined vs SA2F motion."""
        d = self.output_delay                      # the first d outputs are before the segment
        vc, vr = self.vertices(batch, coarse[:, d:].detach()), self.vertices(batch, refined[:, d:])
        disp = (vr - vc)[:, :, :FLAME_EYEBALL_START]                       # [B, F, V, 3] mm
        bias = ((disp.mean(1) ** 2).sum(-1)).mean()                        # mm^2
        lid = lambda v: torch.stack([(self._lmk(v, a) - self._lmk(v, b)).norm(dim=-1) for a, b in LID_PAIRS]).mean()
        with torch.no_grad():
            lid_change = lid(vr) / lid(vc) - 1.0
        return {"bias_loss": bias, "bias_mm": bias.detach().sqrt(), "lid_open_change": lid_change}

    def _lmk(self, v: torch.Tensor, i: int) -> torch.Tensor:
        return (v[:, :, self.lmk_faces[i]] * self.lmk_bary[i, :, None]).sum(-2)

    def model_step(self, batch: dict, with_coarse_sync: bool = False) -> dict:
        content, coarse, refined = self.motion(batch["audio"])
        start, d = batch["sync_start"], self.output_delay      # GT frame s = output frame s + d
        camera = self.window(batch["gt_transform"], start)
        images, alpha, gaussians = self.render(batch, self.window(refined, start, d), camera)
        if self.hparams.mouth_mask_radius is not None:
            alpha = alpha * self.mouth_weight(gaussians, camera, images.shape[-2:])

        gt = batch["gt_frames"]
        if gt.shape[-2:] != images.shape[-2:]:
            gt = F.interpolate(gt.flatten(0, 1), size=images.shape[-2:], mode="bilinear").unflatten(0, gt.shape[:2])
        sq = (alpha * (images - gt)) ** 2
        if self.hparams.mask_reduction == "alpha_mean":
            mask_loss = sq.sum() / (alpha.sum() * images.shape[2]).clamp(min=1.0)
        else:
            mask_loss = sq.mean()

        delta = refined - coarse
        out = {"mask_loss": mask_loss, "delta_abs": delta.abs().mean(), "batch_size": images.shape[0]}
        loss = self.lambdas["mask_loss"] * mask_loss
        if self.lambdas["delta_reg"] > 0:
            loss = loss + self.lambdas["delta_reg"] * (delta ** 2).mean()
        d_expr = delta[..., :100]
        eye_loss = ((d_expr @ self.eye_gram) * d_expr).sum(-1).mean()      # mm^2
        out["eye_disp_mm"] = eye_loss.detach().sqrt()
        if self.lambdas["eye_reg"] > 0:
            out["eye_loss"] = eye_loss
            loss = loss + self.lambdas["eye_reg"] * eye_loss
        if self.lambdas["bias_reg"] > 0 or not self.training:      # always log in validation
            geo = self.geometry_terms(batch, coarse, refined)
            out.update(geo)
            if self.lambdas["bias_reg"] > 0:
                loss = loss + self.lambdas["bias_reg"] * geo["bias_loss"]

        if self.expert is not None:
            score, valid = self.expert(images, batch["mel"])
            if valid.any():
                out["sync_loss"] = (1.0 - score[valid]).mean()
                out["sync_score"] = score[valid].mean()
                loss = loss + self.lambdas["sync_loss"] * out["sync_loss"]
            out["sync_valid_frac"] = valid.float().mean()
            if with_coarse_sync:        # sync score without AVSM
                with torch.no_grad():
                    c_images, _, _ = self.render(batch, self.window(coarse, start, d), camera)
                    c_score, c_valid = self.expert(c_images, batch["mel"])
                    if c_valid.any():
                        out["sync_score_coarse"] = c_score[c_valid].mean()
        out["loss"] = loss
        return out

    def _log(self, split: str, out: dict, **kw):
        self.log_dict({f"{split}/{k}": v for k, v in out.items() if torch.is_tensor(v) and v.dim() == 0},
                      sync_dist=True, batch_size=out["batch_size"], **kw)

    def training_step(self, batch, batch_idx):
        out = self.model_step(batch)
        self._log("train", out, on_step=True, on_epoch=True)
        return out["loss"]

    def validation_step(self, batch, batch_idx):
        out = self.model_step(batch, with_coarse_sync=True)
        self.val_loss(out["loss"])
        self._log("val", out, on_step=False, on_epoch=True, prog_bar=True)

    def test_step(self, batch, batch_idx):
        self._log("test", self.model_step(batch, with_coarse_sync=True), on_step=False, on_epoch=True)

    def on_train_start(self):
        self.val_loss_best.reset()

    def on_validation_epoch_end(self):
        self.val_loss_best.update(self.val_loss.compute())
        self.log("val/loss_best", self.val_loss_best.compute(), prog_bar=True, sync_dist=True)
        self.val_loss.reset()
