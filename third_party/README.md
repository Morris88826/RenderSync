# Third-party code

Copied into this repo so training needs no extra checkouts and nothing is downloaded at run time. Changes to the
original code are marked `RenderSync:`.

| Folder | Source | License | Used for |
|---|---|---|---|
| `gagavatar/` | [xg-chu/GAGAvatar](https://github.com/xg-chu/GAGAvatar), from the copy the RenderSync renderer was trained with | MIT (`gagavatar/LICENSE`) | 3D Gaussian head renderer |
| `gagavatar/flame_model/` | FLAME PyTorch / EMOCA, via GAGAvatar | MPG terms in the file headers | FLAME mesh model |
| `gagavatar_track/` | [xg-chu/GAGAvatar_track](https://github.com/xg-chu/GAGAvatar_track) `engines/`; model paths point to `checkpoints/tracker/` and `checkpoints/flame/` | CC BY-NC 4.0 (`gagavatar_track/LICENSE`) | tracking a photo into an avatar (`scripts/track_image.py`) |
| `dinov2/` | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2), ViT backbone code only | Apache-2.0 (`dinov2/LICENSE`) | renderer image encoder |
| `pytorch3d/` | [facebookresearch/pytorch3d](https://github.com/facebookresearch/pytorch3d) `HarmonicEmbedding`, verbatim | BSD-3-Clause | renderer direction encoding |
| `syncnet/` | [Morris88826/SyncNet](https://github.com/Morris88826/SyncNet): network, mel spectrogram (from [Wav2Lip](https://github.com/Rudrabha/Wav2Lip)) | Wav2Lip code: non-commercial research | lip-sync expert for AVSM |
| `syncnet/face_detection/` | S3FD from [1adrianb/face-alignment](https://github.com/1adrianb/face-alignment), via Wav2Lip (box detection only) | BSD-3-Clause | face crop for SyncNet |
| `syncnet_python/` | [joonson/syncnet_python](https://github.com/joonson/syncnet_python) `SyncNetModel.py` | MIT (`syncnet_python/LICENSE.md`) | LSE-C / LSE-D evaluation (`evaluations/evaluate_overall.py`) |
