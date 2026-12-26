"""Frozen audio encoder (Mimi-style, factorized VQ): 16 kHz audio -> 512-d features at 50 Hz.

right_context is the number of future tokens (20 ms each) each transformer layer can see. The checkpoint was trained
with 4; RenderSync uses 0, so offline and streaming features are identical.
"""
from __future__ import annotations

import json
import os

import torch
from safetensors.torch import load_file
from torch import nn

from ..layers.quantizer import FactorizedVectorQuantize
from ..layers.seanet import SEANetEncoder
from ..layers.transformer import ProjectedTransformer, StreamingMultiheadAttention
from .mimi import MimiEncoderWithQuantModel


class AudioEncoder(nn.Module):
    def __init__(self, seanet_args: dict, transformer_args: dict, quantizer_args: dict,
                 sample_rate: int = 16000, frame_rate: int = 50, encoder_dim: int = 512, **_unused):
        super().__init__()
        self.sample_rate, self.frame_rate, self.encoder_dim = sample_rate, frame_rate, encoder_dim
        self.net = MimiEncoderWithQuantModel(
            SEANetEncoder(**seanet_args),
            FactorizedVectorQuantize(**quantizer_args),
            channels=1, sample_rate=sample_rate, frame_rate=frame_rate, causal=True,
            encoder_transformer=ProjectedTransformer(device="cpu", **transformer_args, intermediates_step=2),
        )

    @classmethod
    def from_pretrained(cls, path: str, right_context: int | None = None) -> "AudioEncoder":
        """right_context=None keeps the checkpoint's value."""
        with open(os.path.join(path, "config.json")) as f:
            enc = cls(**json.load(f))
        state = load_file(os.path.join(path, "model.safetensors"))
        # skip the code predictor, only used to train the encoder
        enc.load_state_dict({k: v for k, v in state.items() if k.startswith("net.")}, strict=True)
        if right_context is not None:
            enc.set_right_context(right_context)
        enc.requires_grad_(False)
        return enc.eval()

    def set_right_context(self, right_context: int):
        for m in self.modules():
            if isinstance(m, StreamingMultiheadAttention):
                m.right_context = right_context

    def train(self, mode: bool = True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav [B, 1, S] -> features [B, 512, S // 320]."""
        z_q, _ = self.net(wav, return_intermediates=True)
        if z_q.shape[1] != self.encoder_dim:
            z_q = z_q.transpose(1, 2)
        return z_q
