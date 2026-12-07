"""
Audio-Visual Synchronization Module (AVSM) refiner network g_w (paper Sec. 3.3, Eq. 6-7).

    {dpsi_t, dtheta_t} = g_w(psi_hat_t, theta_hat_t, a_t)
    psi_tilde = psi_hat + dpsi,  theta_tilde = theta_hat + dtheta

Each coarse FLAME frame (25 Hz) is projected to a query token. It cross-attends to the pretrained
audio content features (50 Hz) inside a causal 200 ms window ending at that frame. There is
no future look-ahead, so the module can run streaming with no extra latency. The layers are
cross-attention -> FFN, each with residual + LayerNorm. A zero-initialised head makes
the refiner start as the identity mapping (delta = 0).

Ablation switches:
    residual=False  : predict the refined motion directly instead of a residual (head not zero-initialised)
    use_audio=False : attend to a causal window of past coarse motion instead of audio, which tests whether the
                      gain comes from audio conditioning or just from the extra network

refine_dims:
    "all"      : correct all 112 motion values (the setting of the first AVSM run)
    "expr_jaw" : correct only expression (0:100) and jaw (103:106); head rotation (100:103) and eyes (106:112)
                 pass through from SA2F. The training losses (SyncNet + masked pixels) barely constrain the eyes,
                 so with "all" they drifted to an implausible ~50 deg roll.

eye_null (v2):
    The expression correction d is projected as d @ P, with P [100, 100] the projector onto the expression directions
    that (almost) do not move the eye / brow region (rendersync.training.avsm.eye_null_projector). FLAME expression
    components are global, so without it a mouth correction also moves the eyelids (the v1 checkpoints narrow the
    eyelid opening by ~11%). P is a buffer saved in the checkpoint: AVSMModule sets it before training, and
    inference loads it with the weights. False (v1 checkpoints): no projection, nothing extra in the state dict.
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
        motion_dim: int = 112,          # expr(100) + jaw/pose(6) + eye(6)
        audio_dim: int = 512,           # PASR encoder content features
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        window_tokens: int = 10,        # 10 x 20 ms = 200 ms of past audio
        tokens_per_frame: int = 2,      # 50 Hz audio tokens per 25 Hz FLAME frame
        residual: bool = True,
        use_audio: bool = True,
        motion_window: int = 5,         # used when use_audio=False: 5 x 40 ms = 200 ms of past motion
        refine_dims: str = "all",       # "all" | "expr_jaw" (see module docstring)
        eye_null: bool = False,         # project the expression correction off the eye region (see module docstring)
    ):
        super().__init__()
        self.motion_dim = motion_dim
        self.residual = residual
        self.use_audio = use_audio
        # keys/values: audio tokens (k per frame) or past coarse-motion frames (1 per frame)
        self.window_tokens = window_tokens if use_audio else motion_window
        self.tokens_per_frame = tokens_per_frame if use_audio else 1

        self.motion_in = nn.Sequential(nn.Linear(motion_dim, d_model), nn.LayerNorm(d_model))
        kv_dim = audio_dim if use_audio else motion_dim
        self.audio_in = nn.Sequential(nn.Linear(kv_dim, d_model), nn.LayerNorm(d_model))   # key/value projection
        # learned position of each key inside the window (0 = oldest, W-1 = current)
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
        self.register_buffer("refine_mask", mask, persistent=False)   # not saved: old checkpoints load unchanged
        self.eye_null = eye_null
        self._eye_proj_set = False
        if eye_null:
            assert motion_dim == 112, "eye_null assumes expr(100) first"
            self.register_buffer("eye_proj", torch.full((100, 100), float("nan")))   # set_eye_projector / checkpoint
        if residual:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    @torch.no_grad()
    def set_eye_projector(self, proj: torch.Tensor):
        """proj [100, 100]: projector onto the expression directions that do not move the eye region."""
        assert self.eye_null, "set_eye_projector needs eye_null=True"
        self.eye_proj.copy_(proj)
        self._eye_proj_set = True

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if self.eye_null and prefix + "eye_proj" in state_dict:
            self._eye_proj_set = bool(torch.isfinite(state_dict[prefix + "eye_proj"]).all())

    def _audio_windows(self, audio: torch.Tensor, num_frames: int):
        """
        audio: [B, T, d] key tokens. For FLAME frame t, the last token it covers is k*t + (k-1) (for 50 Hz audio the
        stride-2, kernel-3 causal rate adaptor in DirectFlameHead also ends there; for motion keys k = 1).
        Returns kv [B, F, W, d] and key_padding_mask [B, F, W] (True = padding before the clip start).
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
        """
        motion:     [B, F, motion_dim] coarse FLAME params from SA2F (25 Hz)
        audio_feat: [B, audio_dim, T50] encoder content features (50 Hz), as from SA2F.get_features
        Returns the refined motion [B, F, motion_dim] (motion + delta, or the direct prediction if residual=False).
        """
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
        return torch.where(self.refine_mask, refined, motion)   # values outside refine_dims pass through
