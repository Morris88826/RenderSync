# Configs

Every paper experiment is a combination of these files, run from the repo root with
`python train.py fit -c ... -c ...` (`default.yaml`, holding the trainer, W&B logger and checkpointing, is loaded
automatically).

```
default.yaml          trainer / W&B logger / checkpointing (shared)
data/sa2f.yaml        audio + tracked FLAME, 3 s segments
data/avsm.yaml        audio + video frames + reference avatar
sa2f/la0.yaml         SA2F,   0 ms look-ahead (strictly causal)
sa2f/la80.yaml        SA2F,  80 ms look-ahead (output delay 2 x 40 ms)
sa2f/la200.yaml       SA2F, 200 ms look-ahead (output delay 5 x 40 ms)
avsm/la{0,80,200}     AVSM on top of the matching SA2F (expression + jaw only)
avsm/la200_v2.yaml    AVSM v2: mouth-only pixel loss, eye-safe expression correction, fixed-reshape penalty
ablation/*.yaml       AVSM ablations, applied on top of the main avsm/la*.yaml
```

## Runs

| Step | Configs after `fit` | Used in |
|---|---|---|
| 1. SA2F | `-c configs/data/sa2f.yaml -c configs/sa2f/la{0,80,200}.yaml` | R3b; the chosen one is "Ours (-AVSM)" (R1, R1b) and "SA2F only" (R2) |
| 2. Main AVSM | `-c configs/data/avsm.yaml -c configs/avsm/la<main>.yaml` | "Ours" (R1, R1b, R2 full model), R3b "+ AVSM" |
| 3. Ablations | `... -c configs/avsm/la<main>.yaml -c configs/ablation/<name>.yaml` | R2 |
| 4. Other AVSMs | `-c configs/data/avsm.yaml -c configs/avsm/la<other>.yaml` | R3b "+ AVSM" rows |

Ablations: `no_sync` (λ_sync = 0), `no_mask` (λ_mask = 0), `direct` (no residual), `no_audio` (past motion as keys),
`finetune_sa2f` (no AVSM; SA2F fine-tuned with the same losses).

**Dict arguments are replaced, not merged.** A later `-c` file that sets `lambdas` or `avsm_args` replaces the whole
block of the earlier one; keys it leaves out fall back to the code defaults (`mask_loss` 1.0, `eye_reg` 0,
`refine_dims` all), not to `avsm/la*.yaml`. The ablation files therefore repeat the full block with one value
changed. Check a combination with `python train.py fit -c ... --print_config`.

## Before step 2

- Copy each trained SA2F checkpoint to `checkpoints/sa2f_la{0,80,200}.ckpt`; the AVSM configs read it from there.
- `mask_loss` (λ_mask) is fixed at 700 in `avsm/la*.yaml`, not re-measured for the new SA2F models. (772 gave equal
  gradient to the sync term with the old la200 SA2F; `scripts/avsm_grad_balance.py` in the research repo.)
- `eye_reg` (λ_eye = 0.1 in `avsm/la*.yaml`) keeps the eye / brow vertices as SA2F made them: without it AVSM
  moved them ~3.8 mm on average (SA2F itself: ~0.7 mm), distorting the eyes. Logged as `eye_disp_mm` in every run.
- `avsm/la80` and `avsm/la200` set `data.right_margin_frames` to their SA2F's output delay, so the sync window
  always has motion. AVSM aligns output frame t with GT frame t − delay itself.

## Look-ahead

Only `la0` has no look-ahead. `la80` and `la200` use a causal network whose output is delayed by 80 / 200 ms, so the
face for frame t uses audio up to t + 80 / 200 ms: that is look-ahead, paid for as latency. Describe them as
"causal network with an N ms output delay (N ms look-ahead)", not as "no look-ahead".

## AVSM v2

The v1 AVSMs narrow the eyelid opening by ~11% (half-closed eyes, odd-looking gaze) and widen the jaw. Their pixel
loss covers the whole avatar, and they learned to lower it with one fixed reshape of the face, the same expression
offset in every frame (~3 mm RMS over the face; the sync-only ablation `no_mask` has ~1 mm and natural eyes).
`avsm/la200_v2.yaml` changes three things (details in the docstring of `src/rendersync/training/avsm.py`):

- `mouth_mask_radius: 0.03`: the pixel loss counts only the mouth and chin region (projected FLAME vertices).
- `avsm_args.eye_null: true`: the expression correction is projected off the eye / brow region, so AVSM cannot move
  the eyelids (47 of 100 expression directions remain). `eye_reg` is set to 0.
- `lambdas.bias_reg: 0.1`: penalises the part of the correction that is the same in every frame of a segment (mm²;
  v1 la200 ~9, `no_mask` ~1).

Validation logs `val/lid_open_change` (eyelid opening vs SA2F; v1 ≈ −0.11, target ≈ 0) and `val/bias_mm` (v1 ≈ 3,
target ≲ 1). v1 configs and checkpoints are unchanged by these switches. v2 checkpoints carry their projection and
run with `scripts/infer.py`; `scripts/infer_eye_fix.py` is the after-the-fact patch for v1 checkpoints only.
