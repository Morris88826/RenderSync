"""Audio-Visual Synchronization Module (AVSM), a residual refiner for the SA2F motion.

Each FLAME frame (25 Hz) is a query that cross-attends to the audio features (50 Hz) of the past 200 ms, so no
look-ahead is added. The output head is zero-initialised: training starts from the unrefined motion.

Options:
    residual=False      predict the motion directly instead of a correction (ablation)
    use_audio=False     attend to past motion instead of audio (ablation)
    refine_dims         "all", or "expr_jaw" to leave head rotation and eyes unchanged. The training losses barely
                        constrain the eyes, so they drift with "all".
    eye_null            project the expression correction off the eye / brow region (experimental). The projector is
                        saved in the checkpoint.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, kv, key_padding_mask=None):
        h, _ = self.attn(q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        q = self.norm1(q + self.dropout(h))
        q = self.norm2(q + self.dropout(self.ffn(q)))
        return q


class AVSMRefiner(nn.Module):
    def __init__(
        self,
        motion_dim: int = 112,          # expression 100, pose 6, eyes 6
        audio_dim: int = 512,           # audio encoder features
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        window_tokens: int = 10,        # 200 ms of audio
        tokens_per_frame: int = 2,      # 50 Hz / 25 Hz
        residual: bool = True,
        use_audio: bool = True,
        motion_window: int = 5,         # 200 ms of motion, for use_audio=False
        refine_dims: str = "all",       # "all" or "expr_jaw"
        eye_null: bool = False,
    ):
        super().__init__()
        self.motion_dim = motion_dim
        self.residual = residual
        self.use_audio = use_audio
        # k = keys per frame
        self.window_tokens = window_tokens if use_audio else motion_window
        self.tokens_per_frame = tokens_per_frame if use_audio else 1

        self.motion_in = nn.Sequential(nn.Linear(motion_dim, d_model), nn.LayerNorm(d_model))
        kv_dim = audio_dim if use_audio else motion_dim
        self.audio_in = nn.Sequential(nn.Linear(kv_dim, d_model), nn.LayerNorm(d_model))
        # position in the window, oldest first
        self.audio_pos = nn.Parameter(torch.zeros(self.window_tokens, d_model))
        nn.init.normal_(self.audio_pos, std=0.02)

        self.layers = nn.ModuleList(
            [CrossAttentionLayer(d_model, num_heads, dim_feedforward, dropout) for _ in range(num_layers)]
        )
        self.out = nn.Linear(d_model, motion_dim)
        assert refine_dims in ("all", "expr_jaw"), refine_dims
        mask = torch.ones(motion_dim, dtype=torch.bool)
        if refine_dims == "expr_jaw":
            assert motion_dim == 112, "expr_jaw assumes expr(100) | head rot(3) | jaw(3) | eyes(6)"
            mask[100:103] = False
            mask[106:112] = False
        self.refine_dims = refine_dims
        self.register_buffer("refine_mask", mask, persistent=False)
        self.eye_null = eye_null
        self._eye_proj_set = False
        if eye_null:
            assert motion_dim == 112, "eye_null assumes expr(100) first"
            self.register_buffer("eye_proj", torch.full((100, 100), float("nan")))   # set by set_eye_projector or the checkpoint
        if residual:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    @torch.no_grad()
    def set_eye_projector(self, proj: torch.Tensor):
        """proj [100, 100], see rendersync.training.avsm.eye_null_projector."""
        assert self.eye_null, "set_eye_projector needs eye_null=True"
        self.eye_proj.copy_(proj)
        self._eye_proj_set = True

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if self.eye_null and prefix + "eye_proj" in state_dict:
            self._eye_proj_set = bool(torch.isfinite(state_dict[prefix + "eye_proj"]).all())

    def _audio_windows(self, audio: torch.Tensor, num_frames: int):
        """Gather the window of W past tokens for each FLAME frame.

        audio: [B, T, d]. Frame t ends at token k*t + (k-1).
        Returns kv [B, F, W, d] and key_padding_mask [B, F, W] (True before the clip start).
        """
        B, T50, d = audio.shape
        W, k = self.window_tokens, self.tokens_per_frame
        ends = torch.arange(num_frames, device=audio.device) * k + (k - 1)           # [F]
        if ends[-1] >= T50:
            raise ValueError(f"audio has {T50} tokens but {num_frames} frames need {int(ends[-1]) + 1}")
        idx = ends[:, None] - (W - 1) + torch.arange(W, device=audio.device)[None]  # [F, W]
        pad = idx < 0
        kv = audio[:, idx.clamp(min=0)]                                              # [B, F, W, d]
        return kv, pad[None].expand(B, -1, -1)

    def forward(self, motion: torch.Tensor, audio_feat: torch.Tensor) -> torch.Tensor:
        """motion [B, F, motion_dim], audio_feat [B, audio_dim, T50] -> refined motion [B, F, motion_dim]."""
        B, Fr, _ = motion.shape
        keys = audio_feat.transpose(1, 2) if self.use_audio else motion   # [B, T, kv_dim]
        a = self.audio_in(keys)                                           # [B, T, d]
        kv, pad = self._audio_windows(a, Fr)
        kv = kv + self.audio_pos
        d = kv.shape[-1]

        q = self.motion_in(motion).reshape(B * Fr, 1, d)
        kv = kv.reshape(B * Fr, self.window_tokens, d)
        pad = pad.reshape(B * Fr, self.window_tokens)
        for layer in self.layers:
            q = layer(q, kv, key_padding_mask=pad)
        out = self.out(q).reshape(B, Fr, self.motion_dim)
        refined = motion + out if self.residual else out
        if self.eye_null:
            if not self._eye_proj_set:
                raise RuntimeError("AVSMRefiner(eye_null=True): eye projector not set (set_eye_projector or a checkpoint)")
            d_expr = (refined[..., :100] - motion[..., :100]) @ self.eye_proj
            refined = torch.cat([motion[..., :100] + d_expr, refined[..., 100:]], dim=-1)
        return torch.where(self.refine_mask, refined, motion)   # keep the other values
