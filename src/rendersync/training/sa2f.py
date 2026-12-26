"""Stage 1: SA2F training on tracked FLAME motion.

The audio encoder is frozen. The network is causal, and look-ahead comes from the output delay: output frame t is
trained to predict GT frame t - output_delay.

    loss = flame_loss * (L1 expression + L1 pose + L1 eyes) + velocity_loss * L1 of frame differences
"""
from __future__ import annotations

import pytorch_lightning as pl
import torch
from torch.nn import functional as F
from torchmetrics import MeanMetric, MinMetric

from ..models.audio_encoder import AudioEncoder
from ..models.sa2f import SA2F


class SA2FModule(pl.LightningModule):
    def __init__(
        self,
        audio_encoder: str,                     # checkpoints/audio_encoder
        motioncore_args: dict,
        flame_args: dict,
        encoder_right_context: int | None = 0,  # 0 = no future audio
        output_delay: int = 0,                  # look-ahead in frames (40 ms)
        lambdas: dict | None = None,            # loss weights
        learning_rate: float = 1e-4,
        lr_betas: tuple = (0.8, 0.99),
        lr_sch_gamma: float = 0.999996,         # ExponentialLR, per epoch
    ):
        super().__init__()
        assert output_delay >= 0
        self.save_hyperparameters()
        self.lambdas = {"flame_loss": 1.0, "velocity_loss": 0.0, **(lambdas or {})}
        self.encoder = AudioEncoder.from_pretrained(audio_encoder, right_context=encoder_right_context)   # frozen
        self.sa2f = SA2F(motioncore_args, flame_args)
        self.d_expr, self.d_jaw = flame_args["d_expr"], flame_args["d_jaw"]
        self.val_loss = MeanMetric()
        self.val_loss_best = MinMetric()

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """audio [B, S] -> motion [B, F, 112]. Frame t corresponds to GT frame t - delay."""
        return self.sa2f(self.encoder(audio.unsqueeze(1)))

    def align(self, pred: torch.Tensor, gt: torch.Tensor):
        """Align the output with the GT by dropping the first `delay` outputs and last `delay` GT frames."""
        d = self.hparams.output_delay
        return (pred[:, d:], gt[:, :gt.shape[1] - d]) if d > 0 else (pred, gt)

    def compute_losses(self, pred: torch.Tensor, gt: torch.Tensor) -> dict:
        e, j = self.d_expr, self.d_expr + self.d_jaw
        out = {
            "flame_expr_loss": F.l1_loss(pred[..., :e], gt[..., :e]),
            "flame_jaw_loss": F.l1_loss(pred[..., e:j], gt[..., e:j]),
            "flame_eye_loss": F.l1_loss(pred[..., j:], gt[..., j:]),
            "velocity_loss": F.l1_loss(pred.diff(dim=1), gt.diff(dim=1)),
        }
        out["flame_loss"] = out["flame_expr_loss"] + out["flame_jaw_loss"] + out["flame_eye_loss"]
        out["loss"] = self.lambdas["flame_loss"] * out["flame_loss"]
        if self.lambdas["velocity_loss"] > 0:
            out["loss"] = out["loss"] + self.lambdas["velocity_loss"] * out["velocity_loss"]
        return out

    def model_step(self, batch: dict) -> dict:
        pred, gt = self.align(self(batch["audio"]), batch["flame"])
        return self.compute_losses(pred, gt)

    def _log(self, split: str, losses: dict, **kw):
        keys = ["loss", "flame_expr_loss", "flame_jaw_loss", "flame_eye_loss", "velocity_loss"]
        self.log_dict({f"{split}/{k}": losses[k] for k in keys}, sync_dist=True, **kw)

    def training_step(self, batch, batch_idx):
        losses = self.model_step(batch)
        self._log("train", losses, on_step=True, on_epoch=True)
        return losses["loss"]

    def validation_step(self, batch, batch_idx):
        losses = self.model_step(batch)
        self.val_loss(losses["flame_loss"])
        self._log("val", losses, on_step=False, on_epoch=True, prog_bar=True)

    def test_step(self, batch, batch_idx):
        self._log("test", self.model_step(batch), on_step=False, on_epoch=True)

    def on_train_start(self):
        self.val_loss_best.reset()

    def on_validation_epoch_end(self):
        self.val_loss_best.update(self.val_loss.compute())
        self.log("val/loss_best", self.val_loss_best.compute(), prog_bar=True, sync_dist=True)
        self.val_loss.reset()

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.sa2f.parameters(), lr=self.hparams.learning_rate, betas=tuple(self.hparams.lr_betas))
        sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=self.hparams.lr_sch_gamma)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}


def load_sa2f(ckpt_path: str, map_location="cpu"):
    """Load a trained SA2F: (audio encoder, SA2F, output_delay), both frozen."""
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    hp = ckpt["hyper_parameters"]
    encoder = AudioEncoder.from_pretrained(hp["audio_encoder"], right_context=hp["encoder_right_context"])
    sa2f = SA2F(hp["motioncore_args"], hp["flame_args"])
    sa2f.load_state_dict({k[len("sa2f."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("sa2f.")})
    return encoder, sa2f.requires_grad_(False).eval(), hp["output_delay"]
