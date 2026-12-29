<!-- TODO: add the venue to the title once accepted, e.g. "(Venue 2027)" -->
# RenderSync: Streaming FLAME-to-Gaussian Avatars with Renderer-Guided Audio-Driven Motion

<!-- TODO: fill in the links, or delete the badges that do not exist yet -->
<a href="https://arxiv.org/abs/2612.42936">
  <img src="https://img.shields.io/badge/arXiv-2612.42936-%23B31B1B">
</a>
<a href="https://huggingface.co/Morris88826/RenderSync">
  <img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Models-FFD21E">
</a>
<a href="https://morris88826.github.io/RenderSync/"><img src="https://img.shields.io/badge/Demo%20Page-online-brightgreen"></a>
<br>

This is the official repository for the paper

"RenderSync: Streaming FLAME-to-Gaussian Avatars with Renderer-Guided Audio-Driven Motion"

by [Mu-Ruei Tseng](https://github.com/Morris88826), Samir Patro, Xin Li

Texas A&M University, College Station, TX, USA

## Introduction

![Architecture](figures/thumbnail.png)

Audio-driven face animation has recently benefited from advances in audio-to-motion modeling and photorealistic neural rendering. However, these components are often designed in isolation, making it difficult to construct modular systems that operate under strict streaming constraints. In this work, we present a streaming framework that bridges audio-driven FLAME motion prediction with 3D Gaussian avatar rendering. A causal audio encoder and motion predictor (SA2F) process speech in 40 ms steps, with a configurable look-ahead (0–200 ms) that trades latency for accuracy. To improve lip synchronization, a refinement module (AVSM) predicts residual corrections to the FLAME motion and is trained with supervision from rendered frames. This design keeps motion prediction in an explicit FLAME parameter space while keeping the Gaussian renderer frozen, allowing the same trained motion and refinement modules to be reused across identities without per-subject fine-tuning.

For more information, please check out our [Demo Page](https://morris88826.github.io/RenderSync/).

## Highlights
- **Real-time streaming** on a single RTX 4090, with RTF ≤ 0.80 including rendering and 72–272 ms end-to-end latency, depending on the look-ahead ([benchmark](docs/benchmark.md))
- **Renderer-guided lip sync**: AVSM raises LSE-C from 3.57–4.85 to 8.04–9.02 across the three look-aheads, above Ditto (7.16) and SadTalker (7.83)
- **One photo per avatar**: new identities need a single reference image and no per-subject fine-tuning
- **Explicit 3D control**: the motion is FLAME parameters, so the same speech can be rendered from any camera

## Code

The implementation follows the paper: a frozen streaming audio encoder (based on Mimi), a causal transformer that predicts FLAME expression, jaw and eye parameters (SA2F), a lightweight refiner that corrects expression and jaw from the past 200 ms of audio (AVSM), and a frozen GAGAvatar-based 3D Gaussian head renderer at 512×512.

### Installation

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

### Pretrained checkpoints

<!-- TODO: upload the checkpoints -->
```bash
hf download Morris88826/RenderSync --local-dir checkpoints
```

```
checkpoints/
├── audio_encoder/                    streaming audio encoder
├── sa2f_la{0,80,200}.ckpt            SA2F with 0 / 80 / 200 ms look-ahead
├── avsm_la{0,80,200}.ckpt            AVSM trained on the matching SA2F
└── renderer/                         3D Gaussian head renderer
```

The following files are not included.

**FLAME** (needed for rendering). Register and accept the license at [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de),
then get the converted model from GAGAvatar:

```bash
mkdir -p checkpoints/flame
wget https://huggingface.co/xg-chu/GAGAvatar/resolve/main/assets/FLAME_with_eye.pt -P checkpoints/flame
```

**Tracker** (only to make avatars from your own photos):

```bash
mkdir -p checkpoints/tracker/face_alignment
wget https://huggingface.co/xg-chu/GAGAvatar_track/resolve/main/track_resources.tar
tar -xf track_resources.tar -C checkpoints/tracker emica matting vgghead && rm track_resources.tar
wget https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth -P checkpoints/tracker/face_alignment
wget https://www.adrianbulat.com/downloads/python-fan/2DFAN4-cd938726ad.zip -P checkpoints/tracker/face_alignment
```

**Face detector and SyncNet** (only for AVSM training and evaluation):

```bash
mkdir -p checkpoints/syncnet
wget https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth -O checkpoints/syncnet/s3fd.pth
wget http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model -P checkpoints/syncnet
```

AVSM training also needs a lip-sync expert at `checkpoints/syncnet/syncnet_lrs2_80k.ckpt`. Ours is a
Wav2Lip-style SyncNet trained on LRS2; the weights are not released.

### Inference

```bash
# audio + avatar -> outputs/output.mp4
python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt \
    --audio samples/audio.wav --avatar samples/elon_musk.pt

# your own photo as the avatar
python scripts/track_image.py --image photo.jpg                     # -> outputs/avatars/photo.pt
python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt --avatar outputs/avatars/photo.pt
```

Add `--streaming` to feed the audio in 40 ms chunks as a live system would (same result). See [docs/inference.md](docs/inference.md) for all options, multi-view rendering and making avatars.

Streaming in a few lines:

```python
import sys; sys.path[:0] = ["src", "."]          # run from the repository root
import torch
from rendersync.inference import RenderSync

torch.set_num_threads(1)                         # avoids CPU stalls, see docs/benchmark.md

model = RenderSync.load("checkpoints/sa2f_la0.ckpt", avsm_ckpt="checkpoints/avsm_la0.ckpt")
model.set_avatar("samples/elon_musk.pt")

stream = model.stream()
for chunk in mic_chunks:                         # 16 kHz mono samples, any chunk size
    motion = stream.push(chunk)                  # FLAME frames ready so far, [n, 112] at 25 fps
    if motion.shape[0]:
        frames = model.render(motion)            # uint8 [n, 512, 512, 3]
motion = stream.flush()                          # end of speech: remaining frames
if motion.shape[0]:
    frames = model.render(motion)
```

Run `python scripts/benchmark.py` to measure latency and real-time factor on your machine.

### Training

Training clips are listed in `data/metadata.csv`. See [docs/training.md](docs/training.md) for the expected data layout and ablations, and [configs/README.md](configs/README.md) for the configs.

```bash
# 1. SA2F
python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la0.yaml

# 2. copy the best SA2F checkpoint to checkpoints/sa2f_la0.ckpt, then train AVSM on top of it
python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la0.yaml
```

The audio encoder, renderer and SyncNet expert are loaded from `checkpoints/` (see [Pretrained checkpoints](#pretrained-checkpoints)) and kept frozen. Logging uses Weights & Biases.

### Evaluation

See [docs/evaluation.md](docs/evaluation.md) for generating the test videos and computing the image, lip-sync and mouth-region metrics.

### Repository structure

```
RenderSync/
├── src/rendersync/      models (SA2F, AVSM, renderer wrapper), training modules and the inference API
├── scripts/             inference (single / multi-view), avatar tracking, benchmark and evaluation-video generation
├── configs/             training configs (data, SA2F, AVSM, ablations)
├── evaluations/         scoring scripts and saved scores
├── docs/                detailed documentation
├── third_party/         vendored third-party code; see third_party/README.md
├── samples/             demo audio and avatars
└── train.py             training entry point (PyTorch Lightning CLI)
```

## Citation

If you find this work useful, please cite:

```bibtex
@misc{tseng2026rendersyncstreamingflametogaussianavatars,
      title={RenderSync: Streaming FLAME-to-Gaussian Avatars with Renderer-Guided Audio-Driven Motion}, 
      author={Mu-Ruei Tseng and Samir Patro and Xin Li},
      year={2026},
      eprint={2612.42936},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.42936}, 
}
```

## License

The RenderSync source code and pretrained weights are released under the [CC BY-NC 4.0](LICENSE) license
(non-commercial use only).

Third-party code in `third_party/` keeps its original license and file-level notices (see
[third_party/README.md](third_party/README.md)): GAGAvatar (MIT), the GAGAvatar tracker (CC BY-NC 4.0), DINOv2 (Apache-2.0), PyTorch3D (BSD-3-Clause), the
S3FD face detector (BSD-3-Clause), syncnet_python (MIT), and the SyncNet / Wav2Lip training code (non-commercial
research use). The audio encoder builds on Kyutai's Mimi (MIT). The FLAME model is subject to the
[FLAME license](https://flame.is.tue.mpg.de) and is for non-commercial research use only.

## Acknowledgements

This project builds on [GAGAvatar](https://github.com/xg-chu/GAGAvatar) for the Gaussian head renderer,
[Mimi](https://github.com/kyutai-labs/moshi) for the streaming audio encoder, [FLAME](https://flame.is.tue.mpg.de) for
the face model, and [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) and
[syncnet_python](https://github.com/joonson/syncnet_python) for lip-sync supervision and evaluation. We thank the
authors for releasing their code.
