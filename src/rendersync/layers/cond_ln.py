"""CondLNWithFusion, copied from the training repo (src/components/frame_synthesizer.py). Only built when cond_dim is set."""
import torch
from torch import nn


class CondLNWithFusion(nn.Module):
    def __init__(self, c_in=512, c_cond=192, out_channels=512, eps=1e-5, zero_init=True):
        super().__init__()
        self.norm = nn.GroupNorm(1, c_in, eps=eps, affine=False)          # LN over channels per time step
        self.to_affine = nn.Conv1d(c_cond, 2 * c_in, kernel_size=1)       # -> γ, β
        self.gate = nn.Conv1d(c_cond, 1, kernel_size=1)                   # scalar gate per time step
        self.proj = nn.Conv1d(c_in + c_cond, out_channels, kernel_size=1) # mixes [y, gated cond]

        if zero_init:
            nn.init.zeros_(self.to_affine.weight); nn.init.zeros_(self.to_affine.bias)
            nn.init.zeros_(self.gate.weight);      nn.init.zeros_(self.gate.bias)

    def forward(self, x, cond):
        # x:    (B,256,T), cond: (B,192,T)
        # print(x.shape, cond.shape)

        B, C, T = x.shape
        assert cond.shape[0] == B and cond.shape[2] == T

        x_n = self.norm(x.float()).to(x.dtype)
        gamma, beta = torch.chunk(self.to_affine(cond), 2, dim=1)  # (B,512,T) each
        y = (1.0 + gamma) * x_n + beta                            # (B,512,T)

        g = torch.sigmoid(self.gate(cond))                        # (B,1,T)
        cond_norm = nn.functional.group_norm(cond, 1, eps=1e-5)   # stabilize scale
        fused = torch.cat([y, g * cond_norm], dim=1)              # (B,448,T)

        return self.proj(fused) 


