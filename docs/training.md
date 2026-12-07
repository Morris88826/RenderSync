# Training

<!-- TODO: name the dataset and link a preprocessing guide -->
Training clips are listed in `data/metadata.csv` (columns `audio_path, subject_id, split`). Each clip folder contains
`audio.wav`, `driving.pt` (tracked FLAME parameters and camera at 25 fps) and `GT.mp4`; reference avatars are stored
in `<root>/images/<subject>/<clip>.pt`.

Each experiment is a combination of config files, described in [configs/README.md](../configs/README.md). Training is
logged with Weights & Biases; select GPUs with `--trainer.devices "0,1"`. The audio encoder, renderer and SyncNet
expert are loaded from `checkpoints/` and kept frozen.

```bash
# 1. SA2F, one model per look-ahead
python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la0.yaml
python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la80.yaml
python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la200.yaml

# 2. Copy the best SA2F checkpoint to checkpoints/sa2f_la<N>.ckpt, then train AVSM on top of it
python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la0.yaml

# 3. Ablations (25 epochs each): no_sync, no_mask, direct, no_audio, finetune_sa2f
python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la0.yaml -c configs/ablation/no_sync.yaml
```

Each run is named after its configs plus a random id, e.g. `logs/RenderSync/avsm_la0-no_sync-k3x9p2qa/`, which holds
its checkpoints and resolved config. Set the name with `--trainer.logger.name`; resume a run with
`--trainer.logger.version <folder name>`.

Lightning keeps only the best two checkpoints and `last.ckpt` of a run, so copy a checkpoint you want to keep to
`checkpoints/`.

## Stages

- **SA2F** is trained on tracked FLAME parameters with an L1 loss. Look-ahead comes only from the output delay (0, 2 or
  5 frames); the network itself is causal.
- **AVSM** is trained with SA2F, the renderer and the SyncNet expert frozen. Its loss combines the lip-sync loss of the
  expert on rendered frames, a masked reconstruction loss against the ground-truth frames, and an eye-region term that
  keeps the eyes and brows as SA2F predicted them (`eye_reg`; logged as `eye_disp_mm`). See the docstring of
  `src/rendersync/training/avsm.py`. AVSM v2 (`configs/avsm/la200_v2.yaml`) restricts the reconstruction loss to the
  mouth region, makes the correction unable to move the eyes and penalises a fixed reshape of the face; see
  [configs/README.md](../configs/README.md#avsm-v2).
