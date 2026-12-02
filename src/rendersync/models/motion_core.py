import typing as tp

import torch
from torch import nn
from torch.nn import functional as F
from dataclasses import dataclass
from ..layers.streaming import StreamingContainer, StreamingModule
from ..layers.compile import torch_compile_lazy
from ..layers.transformer import StreamingTransformer
from ..layers.cond_ln import CondLNWithFusion

def rot6d_to_matrix(x6: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Convert 6D rotation representation to 3x3 rotation matrices (Zhou et al., CVPR 2019).
    x6: (..., 6) -> returns (..., 3, 3)
    """
    a1 = x6[..., 0:3]
    a2 = x6[..., 3:6]

    b1 = F.normalize(a1, dim=-1, eps=eps)
    # make a2 orthogonal to b1
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    a2_ortho = a2 - dot * b1
    b2 = F.normalize(a2_ortho, dim=-1, eps=eps)
    b3 = torch.cross(b1, b2, dim=-1)
    R = torch.stack([b1, b2, b3], dim=-1)  # (..., 3, 3) columns
    return R

def matrix_to_axis_angle(R: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Convert rotation matrices (..., 3, 3) to axis-angle (..., 3).
    Uses a stable-ish implementation. Good enough for training/inference.
    """
    # trace = R00 + R11 + R22
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    # clamp for numerical stability
    cos_theta = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0)
    theta = torch.acos(cos_theta)

    # axis = (R32 - R23, R13 - R31, R21 - R12) / (2 sin theta)
    rx = R[..., 2, 1] - R[..., 1, 2]
    ry = R[..., 0, 2] - R[..., 2, 0]
    rz = R[..., 1, 0] - R[..., 0, 1]
    axis = torch.stack([rx, ry, rz], dim=-1)

    sin_theta = torch.sin(theta).unsqueeze(-1)
    axis = axis / (2.0 * sin_theta + eps)

    # For very small angles, use first-order approx: axis-angle ≈ 0.5 * vee(R - R^T)
    small = (theta < 1e-3).unsqueeze(-1)
    aa_small = 0.5 * torch.stack([rx, ry, rz], dim=-1)
    aa = axis * theta.unsqueeze(-1)
    aa = torch.where(small, aa_small, aa)
    return aa

def axis_angle_to_matrix(aa: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Convert axis-angle (..., 3) to rotation matrices (..., 3, 3).
    Uses Rodrigues' formula. Safe for near-zero angles.
    """
    theta = aa.norm(dim=-1, keepdim=True)               # (..., 1)
    axis = aa / theta.clamp(min=eps)                    # (..., 3)

    cos_t = torch.cos(theta).unsqueeze(-1)              # (..., 1, 1)
    sin_t = torch.sin(theta).unsqueeze(-1)

    outer = axis.unsqueeze(-1) * axis.unsqueeze(-2)     # (..., 3, 3)

    x, y, z = axis[..., 0:1], axis[..., 1:2], axis[..., 2:3]
    zeros = torch.zeros_like(x)
    K = torch.stack([
        torch.cat([zeros, -z,  y], dim=-1),
        torch.cat([z,  zeros, -x], dim=-1),
        torch.cat([-y,  x, zeros], dim=-1),
    ], dim=-2)                                          # (..., 3, 3)

    I = torch.eye(3, device=aa.device, dtype=aa.dtype).expand(aa.shape[:-1] + (3, 3))
    R = cos_t * I + (1.0 - cos_t) * outer + sin_t * K

    small = (theta < eps).unsqueeze(-1)                 # (..., 1, 1)
    return torch.where(small, I, R)


def compose_rotations(R_prev: torch.Tensor, dR: torch.Tensor) -> torch.Tensor:
    """
    Compose rotations: R_t = R_prev @ dR
    R_prev: (..., 3, 3), dR: (..., 3, 3)
    """
    return R_prev @ dR


# ----------------------------
# Core modules
# ----------------------------

class StreamingMotionCore(StreamingContainer):
    def __init__(
        self,
        input_dimension=512,
        output_dimension=256,
        d_model=256,
        num_heads=4,
        b1_layers=2,
        b2_layers=2,
        b3_layers=1,
        causal=True,
        context=200,
        right_context=0,
        conv_layout=True,
        positional_embedding="rope",
        max_period=10000,
        dim_feedforward=1024,
        cond_dim=None,   # optional identity/style conditioning
    ):
        super().__init__()
        self.conv_layout = conv_layout
        self.cond_dim = cond_dim

        self.input_proj = (
            nn.Identity() if input_dimension == d_model
            else nn.Linear(input_dimension, d_model, bias=False)
        )

        self.b1_transformer = StreamingTransformer(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=b1_layers,
            dim_feedforward=dim_feedforward,
            causal=causal,
            context=context,
            right_context=right_context,
            positional_embedding=positional_embedding,
            max_period=max_period,
        )

        self.b2_transformer = StreamingTransformer(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=b2_layers,
            dim_feedforward=dim_feedforward,
            causal=causal,
            context=context,
            right_context=right_context,
            positional_embedding=positional_embedding,
            max_period=max_period,
        )

        self.b3_transformer = StreamingTransformer(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=b3_layers,
            dim_feedforward=dim_feedforward,
            causal=causal,
            context=context,
            right_context=right_context,
            positional_embedding=positional_embedding,
            max_period=max_period,
        )

        if cond_dim is not None:
            self.c1 = CondLNWithFusion(c_in=d_model, c_cond=cond_dim, out_channels=d_model, zero_init=True)
            self.c2 = CondLNWithFusion(c_in=d_model, c_cond=cond_dim, out_channels=d_model, zero_init=True)
        else:
            self.c1 = None
            self.c2 = None

        self.output_proj = (
            nn.Identity() if output_dimension == d_model
            else nn.Linear(d_model, output_dimension, bias=False)
        )

        self.out_norm = nn.LayerNorm(output_dimension)

    def forward(self, x, cond=None, *args, **kwargs):
        if self.conv_layout:
            x = x.transpose(1, 2)  # [B, T, C]

        x = self.input_proj(x)

        z = self.b1_transformer(x, *args, **kwargs)
        if self.c1 is not None:
            z = self.c1(z.transpose(1, 2), cond).transpose(1, 2)

        z = self.b2_transformer(z, *args, **kwargs)
        if self.c2 is not None:
            z = self.c2(z.transpose(1, 2), cond).transpose(1, 2)

        z = self.b3_transformer(z, *args, **kwargs)
        z = self.output_proj(z)
        z = self.out_norm(z)

        if self.conv_layout:
            z = z.transpose(1, 2)

        return z

class ExpressionJawHead(nn.Module):
    """
    Deterministic head for audio-driven components (expression + jaw).
    Input:  h [B, D, T]
    Output: y [B, D_expjaw, T]
    """
    def __init__(self, d_model: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(d_model, out_dim, kernel_size=1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)

@dataclass
class _FlameHeadState:
    # Causal buffer: last (kernel_size - 1) encoder frames from the previous chunk.
    # Prepended to each new chunk so the stride-2 conv sees the correct history.
    buffer: torch.Tensor  # [B, C, kernel_size - 1]

    def reset(self):
        self.buffer.zero_()


class DirectFlameHead(StreamingModule[_FlameHeadState]):
    """
    Direct FLAME predictor:
    Input:
        emb: [B, C, T50]
    Output:
        direct FLAME params at 25 Hz

    In streaming mode maintains a 2-frame causal buffer so the stride-2
    conv produces the correct number of output frames (1 per 2 encoder frames)
    without reapplying zero-padding at every chunk boundary.
    """
    _KERNEL = 3
    _STRIDE = 2

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        expr_dim: int = 100,
        jaw_dim: int = 6,
        eye_dim: int = 6,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.expr_dim = expr_dim
        self.jaw_dim = jaw_dim
        self.eye_dim = eye_dim

        self.rate_adaptor = nn.Conv1d(
            input_dim, hidden_dim, kernel_size=self._KERNEL, stride=self._STRIDE,
            padding=0, bias=False,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.expr_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, expr_dim),
        )
        self.jaw_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, jaw_dim),
        )
        self.eye_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, eye_dim),
        )

    def _init_streaming_state(self, batch_size: int) -> _FlameHeadState:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        buf = torch.zeros(batch_size, self.input_dim, self._KERNEL - 1, device=device, dtype=dtype)
        return _FlameHeadState(buffer=buf)

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        z = z.transpose(1, 2)        # [B, T, H]
        z = self.norm(z)
        expr = self.expr_head(z)
        jaw  = self.jaw_head(z)
        eye  = self.eye_head(z)
        return torch.cat([expr, jaw, eye], dim=-1)  # [B, T, 112]

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        # emb: [B, C, T50]
        state = self._streaming_state
        if state is None:
            # Offline: apply full causal padding once and run conv.
            emb = F.pad(emb, (self._KERNEL - 1, 0))
            z = self.rate_adaptor(emb)
        else:
            # Streaming: prepend the causal buffer, run conv, update buffer.
            emb = torch.cat([state.buffer, emb], dim=2)
            z = self.rate_adaptor(emb)           # [B, H, n_out]  (may be 0)
            # Remaining frames after the last complete conv window become the new buffer.
            # Never pad — a short buffer just means the next chunk needs more frames
            # before the next output (correct stride-2 behaviour).
            consumed = z.shape[-1] * self._STRIDE
            state.buffer = emb[:, :, consumed:].detach()

        return self._decode(z)

class ResidualPoseHead(nn.Module):
    def __init__(self, d_model: int, ema_alpha: float = 0.85, init_identity: bool = True):
        super().__init__()
        self.ema_alpha = ema_alpha

        self.net = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(d_model, 6, kernel_size=1),
        )

        self.register_buffer("_has_state", torch.tensor(False), persistent=False)
        self.register_buffer("_R_prev", torch.eye(3).unsqueeze(0), persistent=False)  # [1,3,3]

        if init_identity:
            nn.init.zeros_(self.net[-1].weight)
            if self.net[-1].bias is not None:
                # 6D identity rotation = first two columns of I = [1,0,0, 0,1,0]
                # so dR = I at init → R_t = R_prev @ I = R_prev (pose_init is preserved)
                with torch.no_grad():
                    self.net[-1].bias.copy_(torch.tensor([1., 0., 0., 0., 1., 0.]))

    def reset_streaming_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        R_init: torch.Tensor | None = None,  # [B, 3, 3]
    ):
        self._has_state = torch.tensor(True, device=device)
        if R_init is not None:
            r = R_init.to(device=device, dtype=dtype)
            if r.dim() == 2:          # [3,3] → [1,3,3]
                r = r.unsqueeze(0)
            if r.shape[0] != batch_size:
                r = r.expand(batch_size, -1, -1)
            self._R_prev = r.contiguous()
        else:
            self._R_prev = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(batch_size, 1, 1)

    def forward(self, h: torch.Tensor):
        """
        h: [B, D, T]
        Returns:
            "deltaR": predicted delta rotation matrices [B, T, 3, 3]
            "R":      accumulated absolute rotation matrices [B, T, 3, 3]
        """
        B, _, T = h.shape
        device, dtype = h.device, h.dtype
        if not bool(self._has_state.item()) or self._R_prev.shape[0] != B:
            self.reset_streaming_state(B, device, dtype)

        d6 = self.net(h).transpose(1, 2)  # [B, T, 6]
        dR = rot6d_to_matrix(d6)          # [B, T, 3, 3]

        R_out = []
        R_prev = self._R_prev
        for t in range(T):
            R_t = compose_rotations(R_prev, dR[:, t])  # [B, 3, 3]
            R_out.append(R_t.unsqueeze(1))
            R_prev = R_t

        self._R_prev = R_prev.detach()

        return {
            "deltaR": dR,                          # [B, T, 3, 3]
            "R": torch.cat(R_out, dim=1),          # [B, T, 3, 3]
        }