"""Stage 2: AVSM training (renderer-in-the-loop refinement of SA2F motion).

    frozen SA2F    : audio -> content features a (50 Hz), coarse motion m (25 Hz)
    AVSM (trained) : m_refined = m + g(m, a)        g attends to the 200 ms of PAST audio ending at each frame
    frozen renderer: images = R(m_refined; reference avatar, GT camera)
    frozen SyncNet : sync score S(images, audio)

    loss = sync_loss x (1 - S) + mask_loss x mean over avatar pixels of (alpha x (images - GT))^2
         + eye_reg x mean over eye / brow vertices of |FLAME(refined) - FLAME(SA2F)|^2  (mm^2)

The eye term: FLAME's 100 expression components are global, so a correction made for the mouth also moves the
eyelids and brows, which neither SyncNet (lower half only) nor the pixel loss (small area, unpredictable blinks)
constrains. It keeps the upper face as SA2F made it. Expression is linear in FLAME, so the term is exact
and cheap: d^T G d with G = E_eye^T E_eye / n_eye (100 x 100), d the expression correction.

Frames are indexed by output time, as SA2F emits them: with an SA2F output delay d, output frame t describes GT
frame t - d. AVSM refines frame t from audio up to output time t, so it adds no look-ahead or latency.

Checkpoints hold only the trained weights (refiner, or SA2F for finetune_sa2f); the frozen parts are rebuilt from
the paths in the hyper-parameters.

Ablations (same data, losses, renderer and training loop):
    lambdas.sync_loss = 0 / lambdas.mask_loss = 0   loss terms
    avsm_args.residual = False                      predict the motion directly instead of a correction
    avsm_args.use_audio = False                     attend to past coarse motion instead of audio
    use_refiner = False, finetune_sa2f = True       control: no AVSM; fine-tune SA2F with the same losses
"""
from __future__ import annotations

import warnings
from typing import Any

import pytorch_lightning as pl
import torch
from torch.nn import functional as F
from torchmetrics import MeanMetric, MinMetric

from ..models.avsm import AVSMRefiner
from ..models.renderer import GSRenderer
from ..models.syncnet import SYNCNET_T, SyncNetExpert
from .sa2f import load_sa2f

EYE_LANDMARKS = list(range(17, 27)) + list(range(36, 48))     # brows + eyes of the 68-point scheme
FLAME_EYEBALL_START = 3931                                     # vertices 3931: are the eyeballs (eye pose, not expr)


def eye_region_gram(flame_path: str, radius: float = 0.015) -> torch.Tensor:
    """G [100, 100] such that d^T G d = mean over eye / brow vertices of the squared displacement (mm^2) that the
    expression offset d produces. Eye region: template vertices within `radius` (m) of the brow / eye landmarks."""
    f = torch.load(flame_path, map_location="cpu", weights_only=False)
    fm, lm = f["flame_model"], f["lmk_embeddings"]
    v, faces = torch.as_tensor(fm["v_template"]).float(), torch.as_tensor(fm["f"]).long()
    fi = torch.as_tensor(lm["full_lmk_faces_idx"])[0].long()
    bc = torch.as_tensor(lm["full_lmk_bary_coords"])[0].float()
    lmk = (v[faces[fi[EYE_LANDMARKS]]] * bc[EYE_LANDMARKS, :, None]).sum(1)
    region = (torch.cdist(v, lmk).min(1).values < radius) & (torch.arange(len(v)) < FLAME_EYEBALL_START)
    e = torch.as_tensor(fm["shapedirs"])[region, :, 300:400].float() * 1000.0     # mm per unit of expression
    return torch.einsum("vck,vcl->kl", e, e) / int(region.sum())


class AVSMModule(pl.LightningModule):
    def __init__(
        self,
        sa2f_ckpt: str,                         # trained SA2F (Stage 1)
        renderer: str,                          # checkpoints/renderer
        flame: str,                             # checkpoints/flame/FLAME_with_eye.pt
        syncnet_ckpt: str | None,               # None: no sync loss
        s3fd: str,                              # face detector weights for SyncNet's face crop
        avsm_args: dict | None = None,          # AVSMRefiner arguments
        lambdas: dict | None = None,            # {"sync_loss", "mask_loss", "delta_reg", "eye_reg"}
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-2,
        detector_batch_size: int = 32,
        use_refiner: bool = True,
        finetune_sa2f: bool = False,
        mask_reduction: str = "alpha_mean",     # "alpha_mean": mean over avatar pixels; "mean": over all pixels
        eye_radius: float = 0.015,              # eye / brow region for eye_reg: vertices within this (m) of landmarks
    ):
        super().__init__()
        assert mask_reduction in ("alpha_mean", "mean"), mask_reduction
        assert use_refiner or finetune_sa2f, "nothing to train: set use_refiner and/or finetune_sa2f"
        self.save_hyperparameters()
        self.strict_loading = False             # checkpoints hold only the trained weights
        self.lambdas = {"sync_loss": 1.0, "mask_loss": 1.0, "delta_reg": 0.0, "eye_reg": 0.0, **(lambdas or {})}

        self.encoder, self.sa2f, self.output_delay = load_sa2f(sa2f_ckpt)
        self.sa2f_ref = None
        if finetune_sa2f:      # control run: train SA2F itself (the audio encoder stays frozen)
            self.sa2f.requires_grad_(True)
            self.sa2f_ref = load_sa2f(sa2f_ckpt)[1].requires_grad_(False)   # frozen original, for eye_reg
        self.register_buffer("eye_gram", eye_region_gram(flame, eye_radius), persistent=False)
        self.renderer = GSRenderer.from_pretrained(renderer, flame)
        if syncnet_ckpt is None:
            warnings.warn("AVSMModule: syncnet_ckpt is None -> no sync loss")
            self.expert = None
        else:
            self.expert = SyncNetExpert(syncnet_ckpt, s3fd, detector_batch_size=detector_batch_size)
        self.refiner = AVSMRefiner(**(avsm_args or {})) if use_refiner else None
        self.trained_prefixes = (("refiner.",) if use_refiner else ()) + (("sa2f.",) if finetune_sa2f else ())

        self.val_loss = MeanMetric()
        self.val_loss_best = MinMetric()

    # ------------------------------------------------------------------ setup
    def train(self, mode: bool = True):
        super().train(mode)
        self.sa2f.train(mode and self.hparams.finetune_sa2f)    # frozen SA2F stays in eval mode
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

    # ------------------------------------------------------------------ motion
    def motion(self, audio: torch.Tensor):
        """audio [B, S] -> content [B, 512, T50], coarse and refined motion [B, F, 112] (output time)."""
        content = self.encoder(audio.unsqueeze(1))
        with torch.set_grad_enabled(self.hparams.finetune_sa2f and torch.is_grad_enabled()):
            coarse = self.sa2f(content)
        refined = self.refiner(coarse, content) if self.refiner is not None else coarse
        if self.sa2f_ref is not None:     # finetune_sa2f: measure corrections against the original SA2F
            with torch.no_grad():
                coarse = self.sa2f_ref(content)
        return content, coarse, refined

    def window(self, x: torch.Tensor, start: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """x [B, F, ...] -> x[b, start[b] + offset : start[b] + offset + 5]."""
        idx = start[:, None] + offset + torch.arange(SYNCNET_T, device=x.device)[None]
        assert int(idx.max()) < x.shape[1], "sync window past the end: set data right_margin_frames >= output_delay"
        return x[torch.arange(x.shape[0], device=x.device)[:, None], idx]

    def render(self, batch: dict, motion: torch.Tensor, camera: torch.Tensor):
        """motion [B, 5, 112], camera [B, 5, 3, 4] -> images [B, 5, 3, H, W], alpha [B, 5, 1, H, W]."""
        self.renderer.set_avatar(batch["f_image"], {"plane_points": batch["plane_points"], "plane_dirs": batch["plane_dirs"]})
        shape = batch["shape"][:, None].expand(-1, motion.shape[1], -1)
        images, gaussians = self.renderer(torch.cat([shape, motion], dim=-1), camera)
        return images, self.renderer.render_alpha(gaussians, camera, images.shape[-2:])

    # ------------------------------------------------------------------ losses
    def model_step(self, batch: dict, with_coarse_sync: bool = False) -> dict:
        content, coarse, refined = self.motion(batch["audio"])
        start, d = batch["sync_start"], self.output_delay      # GT frame s is output frame s + d
        camera = self.window(batch["gt_transform"], start)
        images, alpha = self.render(batch, self.window(refined, start, d), camera)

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
        eye_loss = ((d_expr @ self.eye_gram) * d_expr).sum(-1).mean()      # mm^2, all frames
        out["eye_disp_mm"] = eye_loss.detach().sqrt()                        # logged even when eye_reg = 0
        if self.lambdas["eye_reg"] > 0:
            out["eye_loss"] = eye_loss
            loss = loss + self.lambdas["eye_reg"] * eye_loss

        if self.expert is not None:
            score, valid = self.expert(images, batch["mel"])
            if valid.any():
                out["sync_loss"] = (1.0 - score[valid]).mean()
                out["sync_score"] = score[valid].mean()
                loss = loss + self.lambdas["sync_loss"] * out["sync_loss"]
            out["sync_valid_frac"] = valid.float().mean()
            if with_coarse_sync:        # sync score of the unrefined SA2F motion, for comparison
                with torch.no_grad():
                    c_images, _ = self.render(batch, self.window(coarse, start, d), camera)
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
