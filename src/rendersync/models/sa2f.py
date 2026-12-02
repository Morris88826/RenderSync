"""SA2F network: audio content features (50 Hz) -> causal motion core -> FLAME motion (25 Hz).

Output per frame: 112 values = expression (100) | head rotation (3) | jaw (3) | eyes (6).
The audio encoder is a separate module (models.audio_encoder): it is frozen and shared by every SA2F.
"""
from __future__ import annotations

import torch
from torch import nn

from .flame_decoder import MimiFlameMotionDecoderModel
from .motion_core import DirectFlameHead, StreamingMotionCore


class SA2F(nn.Module):
    def __init__(self, motioncore_args: dict, flame_args: dict):
        super().__init__()
        mc, fl = motioncore_args, flame_args
        self.motion_encoder = StreamingMotionCore(
            input_dimension=mc["input_dimension"], output_dimension=mc["output_dimension"], d_model=mc["d_model"],
            num_heads=mc["num_heads"], b1_layers=mc["b1_layers"], b2_layers=mc["b2_layers"], b3_layers=mc["b3_layers"],
            causal=mc["causal"], dim_feedforward=mc["dim_feedforward"], context=mc["context"],
            right_context=mc.get("right_context", 0),
            positional_embedding=mc.get("positional_embedding", "rope"), max_period=mc.get("max_period", 10000),
        )
        self.decoder = MimiFlameMotionDecoderModel(   # stride-2 conv to 25 Hz + expression / jaw / eye heads
            decoder=DirectFlameHead(input_dim=fl["input_dimension"], expr_dim=fl["d_expr"], jaw_dim=fl["d_jaw"],
                                    eye_dim=fl["d_eye"]),
            frame_rate=fl["frame_rate"], output_frame_rate=fl["output_frame_rate"], causal=fl["causal"],
            decoder_transformer=None, torch_compile_decoder=fl.get("torch_compile_decoder", False),
        )

    def forward(self, content: torch.Tensor) -> torch.Tensor:
        """content [B, 512, T50] -> FLAME motion [B, T25, 112]."""
        return self.decoder(self.motion_encoder(content))
