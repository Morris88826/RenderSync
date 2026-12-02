"""Frozen audio content encoder (Mimi-style PASR + factorized VQ): 16 kHz waveform -> 512-d features at 50 Hz.

Shared by every SA2F and never trained here. Loaded from checkpoints/audio_encoder/ (model.safetensors + config.json).

right_context: the encoder's transformer may attend `right_context` future tokens (20 ms each) in every layer.
The checkpoint was trained with 4. RenderSync sets 0 so the features contain no future audio. Then encoding a whole
segment (training) gives exactly the features of streaming it in 40 ms steps (inference).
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
        """path: checkpoints/audio_encoder. right_context: None keeps the checkpoint's value."""
        with open(os.path.join(path, "config.json")) as f:
            enc = cls(**json.load(f))
        state = load_file(os.path.join(path, "model.safetensors"))
        # the checkpoint also holds the code predictor used to train the encoder; it is not part of this model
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
        return super().train(False)    # always frozen

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav [B, 1, S] -> quantized content features [B, 512, S // 320]."""
        z_q, _ = self.net(wav, return_intermediates=True)
        if z_q.shape[1] != self.encoder_dim:
            z_q = z_q.transpose(1, 2)
        return z_q
