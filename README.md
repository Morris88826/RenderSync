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

Official implementation of **RenderSync: Streaming FLAME-to-Gaussian Avatars with Renderer-Guided Audio-Driven
Motion**.

<!-- TODO: authors, e.g. [Mu-Ruei Tseng](https://github.com/Morris88826), ... -->
<!-- TODO: affiliation · venue -->

<!-- TODO: add the architecture figure -->
![Architecture](figures/thumbnail.png)

## Overview

RenderSync is a streaming audio-driven 3D talking-head system. It converts speech into FLAME facial motion in 40 ms
steps and renders the motion with a 3D Gaussian head avatar built from a single reference photo.

- **SA2F** (streaming audio-to-FLAME). A frozen streaming audio encoder followed by a causal transformer predicts
  FLAME expression, jaw and eye parameters, one frame per 40 ms of audio. Look-ahead is an explicit design choice:
  the network is causal and its output is delayed by 0, 80 or 200 ms, so each frame sees that much future audio.
- **AVSM** (audio-visual synchronization module). A lightweight refiner (2.6 M parameters) that corrects the
  expression and jaw of each frame by cross-attending to the past 200 ms of audio. It is trained through the
  differentiable renderer with a lip-sync expert (SyncNet) and a masked reconstruction loss. It uses only past audio,
  so it adds no latency.
- **Renderer**. A GAGAvatar-based 3D Gaussian head with a super-resolution network, rendering at 512×512.

<!-- TODO: one or two sentences on the motivation / main result, as in the paper abstract -->

More results are on the [project page](https://morris88826.github.io/RenderSync/).

## Highlights

- **Real-time streaming** at 512×512 on a single RTX 4090: RTF 0.77–0.82 including rendering, with every 40 ms step
  within the frame budget.
- **Low latency**: 72 ms end to end without look-ahead, 275 ms with 200 ms look-ahead.
- **Lightweight lip-sync refinement**: AVSM costs about 2 ms per step and adds no latency.
<!-- TODO: quality highlights from the paper (lip sync, expression accuracy, user study, ...) -->

## Contents

1. [Installation](#installation)
2. [Pretrained models](#pretrained-models)
3. [Inference](#inference)
4. [Streaming performance](#streaming-performance)
5. [Training](#training)
6. [Evaluation](#evaluation)
7. [Repository structure](#repository-structure)
8. [License](#license)
9. [Citation](#citation)
10. [Acknowledgements](#acknowledgements)

## Installation

Tested with Python 3.12, PyTorch 2.4.1 and CUDA 12.1.

```bash
git clone https://github.com/Morris88826/RenderSync.git
cd RenderSync

conda create -n rendersync python=3.12
conda activate rendersync
pip install -r requirements.txt

# 32-channel Gaussian rasterizer from GAGAvatar (CUDA extension; needs nvcc from a CUDA 12.x toolkit)
git clone --recurse-submodules https://github.com/xg-chu/diff-gaussian-rasterization.git
# GCC 13+ no longer includes <cstdint> implicitly; patch the header (harmless on older GCC)
sed -i 's|^#include <iostream>$|#include <cstdint>\n#include <iostream>|' diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h
pip install --no-build-isolation ./diff-gaussian-rasterization
rm -rf ./diff-gaussian-rasterization
```

## Pretrained models

<!-- TODO: upload the checkpoints and check the repo id -->
Download the checkpoints into `checkpoints/`:

```bash
hf download Morris88826/RenderSync --local-dir checkpoints
```

```
checkpoints/
├── audio_encoder/               frozen streaming audio encoder
├── sa2f_la{0,80,200}.ckpt       SA2F with 0 / 80 / 200 ms look-ahead
├── avsm_la{0,200}.ckpt          AVSM trained on the matching SA2F
├── renderer/                    3D Gaussian head renderer
├── syncnet/
│   ├── syncnet_lrs2_80k.ckpt    lip-sync expert used to train AVSM
│   ├── s3fd.pth                 S3FD face detector
│   └── syncnet_v2.model         independent SyncNet for evaluation (LSE-C / LSE-D)
├── tracker/                     GAGAvatar tracker models, only for new avatars (scripts/track_image.py)
│   ├── emica/  vgghead/  matting/  face_alignment/
└── flame/FLAME_with_eye.pt      FLAME model (not included, see below)
```

**FLAME.** The FLAME model cannot be redistributed. Register at [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de)
and place the converted model at `checkpoints/flame/FLAME_with_eye.pt`.
<!-- TODO: link the conversion script / GAGAvatar instructions for FLAME_with_eye.pt -->

`syncnet_v2.model` is the public SyncNet of [syncnet_python](https://github.com/joonson/syncnet_python)
(`download_model.sh`). It is used only for evaluation and is distinct from the expert used in training.

## Inference

Generate a video from an audio clip and an avatar:

```bash
# SA2F only
python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --audio samples/audio.wav --avatar samples/elon_musk.pt

# SA2F + AVSM, with audio fed in 40 ms chunks as in a live system
python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt --streaming
```

The output is written to `outputs/output.mp4`. By default the whole clip is processed at once; `--streaming` produces
the same motion incrementally. `python scripts/check_streaming.py` verifies that the two modes agree.

Avatars are tracked reference photos stored as `.pt` files. `samples/` contains a demo avatar (`elon_musk.pt`) and
further examples in `samples/images/` (avatars) and `samples/videos/<id>/` (speech with tracked FLAME parameters).
To make an avatar from your own photo, track it with GAGAvatar's image tracker:

```bash
python scripts/track_image.py --image photo.jpg        # -> outputs/avatars/photo.pt, photo.png, photo_vis.png
python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --avatar outputs/avatars/photo.pt --audio samples/audio.wav
```

Use a sharp, roughly frontal photo with the whole head visible, eyes open and mouth closed, and check the fitted mesh
in `photo_vis.png`. `--image` also takes a folder; `--no_matting` keeps the background.

To render with the head and eye pose of a tracked video ("+GT pose"), pass its tracking file:
`python scripts/infer.py ... --pose evaluations/data/GT/driving_params/<id>.pt`.

### Python API

Streaming use, as audio arrives in real time:

```python
import sys; sys.path[:0] = ["src", "."]
import torch
from rendersync.inference import RenderSync

torch.set_num_threads(1)                 # see "Streaming performance"

model = RenderSync.load("checkpoints/sa2f_la0.ckpt", avsm_ckpt="checkpoints/avsm_la0.ckpt")
model.set_avatar("samples/elon_musk.pt")

stream = model.stream()
for chunk in mic_chunks:                 # 16 kHz mono samples, any chunk size
    motion = stream.push(chunk)          # FLAME frames ready so far, [n, 112] at 25 fps
    if motion.shape[0]:
        frames = model.render(motion)    # uint8 [n, 512, 512, 3]
motion = stream.flush()                  # end of speech: remaining frames
```

For a complete clip, use `model.motion_offline(wav)` or `model.motion_streaming(wav)`, then `model.render(motion)`.

## Streaming performance

```bash
python scripts/benchmark.py                                                       # the three SA2F models
python scripts/benchmark.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt
```

The benchmark reports the one-time setup cost (model loading, avatar encoding), the time of each stage per 40 ms
step (audio encoder, SA2F, AVSM, renderer), the real-time factor (RTF), and the latency of the first frame and in
steady state. Latency covers the 40 ms audio chunk, the look-ahead and all computation including rendering; it
excludes sound-device buffering, video encoding and display. Run one model per call for cold-start numbers. On a
single RTX 4090 at 512×512:

| Model | Look-ahead | Step compute (p50) | RTF (motion / + render) | Latency |
|---|---:|---:|---:|---:|
| SA2F la0 + AVSM | 0 ms | 30.5 ms | 0.41 / 0.77 | 72 ms |
| SA2F la80 + AVSM | 80 ms | 30.6 ms | 0.41 / 0.77 | 151 ms |
| SA2F la200 + AVSM | 200 ms | 31.9 ms | 0.43 / 0.82 | 275 ms |

**CPU threads.** Use a single PyTorch CPU thread (`torch.set_num_threads(1)`, the benchmark default). The per-step
CPU work is small, and PyTorch's default of one thread per core can stall the process for tens of milliseconds,
particularly in containers with a CPU limit.

## Training

<!-- TODO: name the dataset and link a preprocessing guide -->
Training clips are listed in `data/metadata.csv` (columns `audio_path, subject_id, split`). Each clip folder contains
`audio.wav`, `driving.pt` (tracked FLAME parameters and camera at 25 fps) and `GT.mp4`; reference avatars are stored
in `<root>/images/<subject>/<clip>.pt`.

Each experiment is a combination of config files, described in [configs/README.md](configs/README.md). Training is
logged with Weights & Biases; select GPUs with `--trainer.devices "0,1"`. The audio encoder, renderer and SyncNet
expert are loaded from `checkpoints/` and kept frozen.

```bash
# 1. SA2F, one model per look-ahead
python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la0.yaml   --trainer.logger.name sa2f_la0
python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la80.yaml  --trainer.logger.name sa2f_la80
python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la200.yaml --trainer.logger.name sa2f_la200

# 2. Copy the best SA2F checkpoint to checkpoints/sa2f_la<N>.ckpt, then train AVSM on top of it
python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la0.yaml --trainer.logger.name avsm_la0

# 3. Ablations: no_sync, no_mask, direct, no_audio, finetune_sa2f
python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la0.yaml -c configs/ablation/no_sync.yaml \
    --trainer.logger.name avsm_la0_no_sync
```

Each run writes its checkpoints and resolved config to `logs/RenderSync/<run id>/`.

## Evaluation

Methods are compared on held-out clips with image metrics (PSNR, SSIM, LPIPS) against the ground-truth video, and
lip-sync metrics (LSE-C, LSE-D). Evaluation has two steps: generate one video per clip for each method, then score
all videos with the same script.

<!-- TODO: describe the test set (source, number of clips / identities) and how to obtain it -->
```
evaluations/data/
├── metadata.csv               video_id, audio_path, image_path, GT_video_path, driving_path
├── GT/
│   ├── audios/<id>.wav        driving speech (16 kHz)
│   ├── images/<id>.{png,pt}   reference frame and its tracked avatar
│   ├── videos/<id>.mp4        ground-truth video with audio
│   └── driving_params/<id>.pt tracked FLAME parameters and camera
└── <method>/
    ├── <id>.mp4               generated videos, same file names as GT/videos
    └── metrics.json           generation time per clip (optional)
```

**1. Generate.** For RenderSync:

```bash
python scripts/evaluation.py --sa2f checkpoints/sa2f_la0.ckpt                                   # -> evaluations/data/sa2f_la0/
python scripts/evaluation.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt  # -> evaluations/data/sa2f_la0+avsm_la0/
```

Motion is computed in streaming mode (`--offline` processes the whole clip at once). Videos are rendered from a
frontal camera, with head rotation predicted by the model, since the baselines do not receive the ground-truth head
pose; `--camera gt` renders with the tracked ground-truth camera instead. Each run also records the processing time
per clip in `metrics.json`.

Baselines are generated with their official implementations into `evaluations/data/<method>/` using the same clip
file names: [Ditto](https://github.com/antgroup/ditto-talkinghead) in its online (streaming) mode, and
[SadTalker](https://github.com/OpenTalker/SadTalker) with `--still --preprocess full`.

**2. Score.** Two scripts share the same inputs:

```bash
python evaluations/evaluate_overall.py                             # whole frame + lip sync, every method in evaluations/data/
python evaluations/evaluate_mouth.py                               # mouth region, aligned per frame
python evaluations/evaluate_overall.py --methods ditto sadtalker   # selected methods (same option for both scripts)
python evaluations/evaluate_overall.py --summary_only              # rebuild the summary from saved scores
```

| Metric | Script | Definition |
|---|---|---|
| PSNR ↑, SSIM ↑, LPIPS ↓ | overall | Full frame. Generated frames are resized to the ground-truth resolution, and frame *i* is compared with ground-truth frame *i* up to the shorter video. Averaged per clip, then over clips. SSIM follows scikit-image (7×7 uniform window); LPIPS uses AlexNet. |
| LSE-C ↑, LSE-D ↓ | overall | Lip-sync confidence and distance ([Wav2Lip](https://github.com/Rudrabha/Wav2Lip) protocol) using `syncnet_v2.model` from syncnet_python: S3FD face crops, MFCC features of the 16 kHz audio, and an offset search over ±15 frames. All methods are scored against the ground-truth audio, and the ground-truth videos are scored as a reference. |
| Mouth PSNR ↑, SSIM ↑, LPIPS ↓ | mouth | The same metrics on 128×128 mouth crops that are aligned per frame (see below). |

The evaluation SyncNet is independent of the expert used to train AVSM, so the lip-sync scores do not reward
overfitting to the training critic.

**Mouth alignment.** Methods differ in head pose: RenderSync can render from the tracked camera, while 2D baselines
generate their own head motion. To compare mouths rather than poses, `evaluate_mouth.py` detects 68 facial landmarks
([face-alignment](https://github.com/1adrianb/face-alignment)) on every frame of every video, including the ground
truth. Each frame is mapped onto the clip's median ground-truth shape with a similarity transform (scale, rotation,
translation) fitted to the eye and nose landmarks only, so the mouth opening is not normalised away. All videos are
then cropped with the same box around the reference mouth. This removes differences in position, scale and in-plane
rotation for every method alike; out-of-plane head rotation cannot be undone by a 2D transform. Use `--save_crops`
to write side-by-side videos of the ground-truth and generated crops.

Scores are written to `evaluations/results/overall/` and `evaluations/results/mouth/`: one file per method
(`<method>.csv`, one row per clip; `gt.csv` holds the ground-truth lip-sync reference) and `summary.csv` with the mean
per method; the overall summary also lists RTF and FPS from `metrics.json`. Clips that already have a score are
skipped, so an interrupted run can be resumed and new methods can be added incrementally; delete a method's CSV to
re-score it.

## Repository structure

```
RenderSync/
├── src/rendersync/      models (SA2F, AVSM, renderer wrapper), training modules and the inference API
├── configs/             training configs (data, SA2F, AVSM, ablations); see configs/README.md
├── scripts/             inference, streaming check, benchmark and evaluation-video generation
├── evaluations/         evaluation script and saved scores
├── third_party/         vendored third-party code; see third_party/README.md
├── samples/             demo audio and avatars
└── train.py             training entry point (PyTorch Lightning CLI)
```

## License

<!-- TODO: choose a license for RenderSync's code and weights and add a LICENSE file -->
The RenderSync source code and pretrained weights are released under the [TODO](LICENSE) license.

Third-party code in `third_party/` keeps its original license and file-level notices (see
[third_party/README.md](third_party/README.md)): GAGAvatar (MIT), DINOv2 (Apache-2.0), PyTorch3D (BSD-3-Clause), the
S3FD face detector (BSD-3-Clause), syncnet_python (MIT), and the SyncNet / Wav2Lip training code (non-commercial
research use). The audio encoder builds on Kyutai's Mimi (MIT). The FLAME model is subject to the
[FLAME license](https://flame.is.tue.mpg.de) and is for non-commercial research use only.

## Citation

If you find this work useful, please cite:

<!-- TODO: replace with the final BibTeX entry -->
```bibtex
@inproceedings{rendersync,
  title     = {RenderSync: Streaming FLAME-to-Gaussian Avatars with Renderer-Guided Audio-Driven Motion},
  author    = {TODO},
  booktitle = {TODO},
  year      = {TODO}
}
```

## Acknowledgements

This project builds on [GAGAvatar](https://github.com/xg-chu/GAGAvatar) for the Gaussian head renderer,
[Mimi](https://github.com/kyutai-labs/moshi) for the streaming audio encoder, [FLAME](https://flame.is.tue.mpg.de) for
the face model, and [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) and
[syncnet_python](https://github.com/joonson/syncnet_python) for lip-sync supervision and evaluation. We thank the
authors for releasing their code.
