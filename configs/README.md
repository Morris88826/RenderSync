# Configs

Experiments are combinations of these files, run from the repo root with `python train.py fit -c ... -c ...`.
`default.yaml` is loaded automatically.

```
default.yaml          trainer / W&B logger / checkpointing (shared)
data/sa2f.yaml        audio + tracked FLAME, 3 s segments
data/avsm.yaml        audio + video frames + reference avatar
sa2f/la0.yaml         SA2F,   0 ms look-ahead (strictly causal)
sa2f/la80.yaml        SA2F,  80 ms look-ahead (output delay 2 x 40 ms)
sa2f/la200.yaml       SA2F, 200 ms look-ahead (output delay 5 x 40 ms)
avsm/la{0,80,200}     AVSM on top of the matching SA2F (expression + jaw only)
ablation/*.yaml       AVSM ablations, applied on top of the main avsm/la*.yaml
```

## Runs

| Step | Configs after `fit` |
|---|---|
| 1. SA2F | `-c configs/data/sa2f.yaml -c configs/sa2f/la{0,80,200}.yaml` |
| 2. AVSM | `-c configs/data/avsm.yaml -c configs/avsm/la{0,80,200}.yaml` |
| 3. Ablations | `-c configs/data/avsm.yaml -c configs/avsm/la200.yaml -c configs/ablation/<name>.yaml` |

Copy each trained SA2F checkpoint to `checkpoints/sa2f_la{0,80,200}.ckpt` before step 2.

Ablations: `no_sync` (no sync loss), `no_mask` (no reconstruction loss), `direct` (no residual), `no_audio` (attend to
past motion instead of audio), `finetune_sa2f` (no AVSM, SA2F fine-tuned with the same losses).

**Dict arguments are replaced, not merged.** A later config that sets `lambdas` or `avsm_args` replaces the whole
block, and missing keys fall back to the code defaults. The ablation files therefore repeat the full block. Use
`--print_config` to check a combination.

## Notes

- `eye_reg` keeps the eyes and brows close to SA2F. Without it, AVSM moved them by about 3.8 mm on average.
- `right_margin_frames` must equal the output delay of the SA2F, so that the sync window always has motion.
- `la80` and `la200` use a causal network with an output delay of 80 / 200 ms, which adds to the latency.
