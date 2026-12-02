# RenderSync: Streaming FLAME-to-Gaussian Avatars with Renderer-Guided Audio-Driven Motion

<!-- TODO: fill in the links, or delete the badges that do not exist yet -->
<!-- <a href="https://arxiv.org/abs/XXXX.XXXXX">
  <img src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-%23B31B1B">
</a>
<a href="https://huggingface.co/Morris88826/RenderSync">
  <img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Models-FFD21E">
</a>
<a href="https://morris88826.github.io/RenderSync/"><img src="https://img.shields.io/badge/Demo%20Page-online-brightgreen"></a>
<br> -->

This is the official repository for the paper

"RenderSync: Streaming FLAME-to-Gaussian Avatars with Renderer-Guided Audio-Driven Motion"

<!-- TODO: by authors, e.g. [Mu-Ruei Tseng](https://github.com/Morris88826), ... -->

<!-- TODO: affiliation -->


## Introduction

<!-- TODO: add the architecture figure -->
![Architecture](figures/thumbnail.png)

RenderSync is a streaming audio-driven 3D talking-head system. Speech is turned into FLAME facial motion in 40 ms
steps, and the motion drives a 3D Gaussian head avatar built from a single reference photo.

- **SA2F** (streaming audio-to-FLAME): a frozen streaming audio encoder followed by a causal transformer predicts
  FLAME expression, jaw and eye parameters, one frame per 40 ms of audio. Look-ahead is a design choice: a causal
  network whose output is delayed by 0, 80 or 200 ms, so each frame uses that much future audio.
- **AVSM** (audio-visual synchronization module): a lightweight refiner (2.6 M parameters) that corrects the
  expression and jaw of each frame by cross-attending to the past 200 ms of audio. It is trained through the
  renderer with a lip-sync expert (SyncNet) and a masked reconstruction loss. It uses only past audio, so it adds no
  latency.
- **Renderer**: a GAGAvatar 3D Gaussian head with a super-resolution network, at 512×512.

<!-- TODO: one or two sentences on the motivation / main result, as in the paper abstract -->

For more information, please check out our [Demo Page](https://morris88826.github.io/RenderSync/).

## Highlights
- **Real-time streaming** at 512×512 on one RTX 4090: RTF ≈ 0.77–0.82 with rendering, every 40 ms step under the
  frame budget
- **Low latency**: 72 ms end to end without look-ahead, 275 ms with 200 ms look-ahead
- **Lightweight lip-sync refinement**: AVSM costs ≈ 2 ms per step and adds no latency
<!-- TODO: quality highlights from the paper (lip-sync, expression accuracy, user study, ...) -->

## Code

### Installation

Tested with Python 3.12, PyTorch 2.4.1 and CUDA 12.1.

```bash
git clone https://github.com/Morris88826/RenderSync.git
cd RenderSync

conda create -n rendersync python=3.12
conda activate rendersync

pip install -r requirements.txt

# 32-channel Gaussian rasterizer from GAGAvatar (CUDA extension, needs nvcc from a CUDA 12.x toolkit)
git clone --recurse-submodules https://github.com/xg-chu/diff-gaussian-rasterization.git
# GCC 13+ no longer includes <cstdint> implicitly; patch the header (harmless on older GCC)
sed -i 's|^#include <iostream>$|#include <cstdint>\n#include <iostream>|' diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h
pip install --no-build-isolation ./diff-gaussian-rasterization
rm -rf ./diff-gaussian-rasterization
```

### Pretrained checkpoints

<!-- TODO: upload the checkpoints and check the repo id -->
Download the checkpoints into `checkpoints/`:

```bash
hf download Morris88826/RenderSync --local-dir checkpoints
```

```
checkpoints/
  audio_encoder/              frozen streaming audio encoder
  sa2f_la{0,80,200}.ckpt      SA2F with 0 / 80 / 200 ms look-ahead
  avsm_la{0,200}.ckpt         AVSM trained on the matching SA2F
  renderer/                   3D Gaussian head renderer
  syncnet/                    SyncNet and S3FD face detector (training only)
  flame/FLAME_with_eye.pt     FLAME model: NOT included, see below
```
<!-- TODO: check which AVSM checkpoints are released -->

The FLAME model may not be redistributed. Register at [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de), accept the
license, and place `FLAME_with_eye.pt` in `checkpoints/flame/`.
<!-- TODO: say how to obtain FLAME_with_eye.pt (e.g. from the GAGAvatar resources) -->

### Inference

Audio + avatar to video:

```bash
python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --audio samples/audio.wav --avatar samples/elon_musk.pt
python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt --streaming
```

`--streaming` feeds the audio in 40 ms chunks, as a live system would; by default the whole clip is processed at once.
Both give the same motion.

From Python, as audio arrives in real time:

```python
import sys; sys.path[:0] = ["src", "."]
import torch
from rendersync.inference import RenderSync

torch.set_num_threads(1)        # see "Streaming performance" below

model = RenderSync.load("checkpoints/sa2f_la0.ckpt", avsm_ckpt="checkpoints/avsm_la0.ckpt")
model.set_avatar("samples/elon_musk.pt")

stream = model.stream()
for chunk in mic_chunks:                 # 16 kHz mono samples, any size
    motion = stream.push(chunk)          # FLAME frames [n, 112] that are ready (25 fps)
    if motion.shape[0]:
        frames = model.render(motion)    # uint8 [n, 512, 512, 3]
motion = stream.flush()                  # end of speech: the last frames
```

`model.motion_offline(wav)` and `model.motion_streaming(wav)` run a whole clip.
Run `python scripts/check_streaming.py` to verify that streaming and offline inference agree.

Avatars are tracked reference photos (`.pt`, see `samples/elon_musk.pt`).
<!-- TODO: how to make an avatar from your own photo (GAGAvatar_track) -->

### Streaming performance

```bash
python scripts/benchmark.py                                    # the three SA2F models
python scripts/benchmark.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt
```

Reports per-stage time (encoder, SA2F, AVSM, renderer), RTF and latency (40 ms chunk + look-ahead + p95 compute of
one step). On one RTX 4090 at 512×512:

| Model | Look-ahead | Step compute (p50) | RTF (motion / + render) | Latency |
|---|---|---|---|---|
| SA2F la0 + AVSM | 0 ms | 30.5 ms | 0.41 / 0.77 | 72 ms |
| SA2F la80 + AVSM | 80 ms | 30.6 ms | 0.41 / 0.77 | 151 ms |
| SA2F la200 + AVSM | 200 ms | 31.9 ms | 0.43 / 0.82 | 275 ms |

Use one PyTorch CPU thread (`torch.set_num_threads(1)`, the benchmark's default). The per-step CPU work is tiny, and
PyTorch's default of one thread per core can stall the process for tens of milliseconds, especially in containers
with a CPU limit.

### Training

<!-- TODO: name the dataset and link a preprocessing guide -->
Training data is listed in `data/metadata.csv` (columns `audio_path, subject_id, split`). Each clip folder holds
`audio.wav`, `driving.pt` (tracked FLAME parameters at 25 fps) and `GT.mp4`; reference avatars are in
`<root>/images/<subject>/<clip>.pt`.

Every experiment is a combination of configs (see [configs/README.md](configs/README.md)). Logging uses Weights &
Biases; use `--trainer.devices "0,1"` to choose GPUs.

```bash
# 1. SA2F, one per look-ahead
python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la0.yaml   --trainer.logger.name sa2f_la0
python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la200.yaml --trainer.logger.name sa2f_la200

# 2. Copy the best SA2F checkpoint to checkpoints/sa2f_la<N>.ckpt, then train AVSM on it
python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la0.yaml   --trainer.logger.name avsm_la0

# 3. Ablations (no_sync, no_mask, direct, no_audio, finetune_sa2f)
python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la0.yaml -c configs/ablation/no_sync.yaml
```
The audio encoder, renderer and SyncNet are loaded from `checkpoints/` and kept frozen.


## License

<!-- TODO: choose a license for RenderSync's code and weights and add a LICENSE file -->
RenderSync's source code and pretrained weights are released under the [TODO](LICENSE) license.

Third-party code in `third_party/` keeps its original license and file-level notices (see
[third_party/README.md](third_party/README.md)): GAGAvatar (MIT), DINOv2 (Apache-2.0), PyTorch3D (BSD-3-Clause), the
S3FD face detector (BSD-3-Clause), and SyncNet / Wav2Lip code (non-commercial research use). The audio encoder builds
on Kyutai's Mimi (MIT). The FLAME model is subject to the [FLAME license](https://flame.is.tue.mpg.de) and is for
non-commercial research use only.
