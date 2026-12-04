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
steps and renders it with a 3D Gaussian head avatar built from a single reference photo.

- **SA2F** (streaming audio-to-FLAME): a streaming audio encoder and a causal transformer predict FLAME expression,
  jaw and eye parameters, one frame per 40 ms of audio, with a configurable look-ahead of 0, 80 or 200 ms.
- **AVSM** (audio-visual synchronization module): a lightweight refiner that corrects the expression and jaw of each
  frame from the past 200 ms of audio. It is trained through the frozen renderer with a lip-sync expert, and adds no
  latency.
- **Renderer**: a GAGAvatar-based 3D Gaussian head, rendering at 512×512.

On a single RTX 4090, RenderSync runs in real time (RTF ≤ 0.80 including rendering) with 72–272 ms end-to-end latency,
depending on the look-ahead. Videos are on the [demo page](https://anonymized0826.github.io/RenderSync/).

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
```bash
hf download Morris88826/RenderSync --local-dir checkpoints
```

```
checkpoints/
├── audio_encoder/               streaming audio encoder
├── sa2f_la{0,80,200}.ckpt       SA2F with 0 / 80 / 200 ms look-ahead
├── avsm_la{0,200}.ckpt          AVSM trained on the matching SA2F
├── renderer/                    3D Gaussian head renderer
├── syncnet/                     lip-sync expert (training) and SyncNet (evaluation)
├── tracker/                     only to make new avatars from photos
└── flame/FLAME_with_eye.pt      FLAME model (not included, see below)
```

**FLAME.** The FLAME model cannot be redistributed. Register at [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de)
and place the converted model at `checkpoints/flame/FLAME_with_eye.pt`.
<!-- TODO: link the conversion script / GAGAvatar instructions for FLAME_with_eye.pt -->

## Quick start

```bash
# audio + avatar -> outputs/output.mp4
python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt \
    --audio samples/audio.wav --avatar samples/elon_musk.pt

# your own photo as the avatar
python scripts/track_image.py --image photo.jpg                     # -> outputs/avatars/photo.pt
python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt --avatar outputs/avatars/photo.pt
```

Add `--streaming` to feed the audio in 40 ms chunks as a live system would (same result). For the streaming Python
API and all options, see [docs/inference.md](docs/inference.md).

## Documentation

| | |
|---|---|
| [Inference](docs/inference.md) | command-line options, multi-view rendering, making avatars, ground-truth pose, streaming Python API |
| [Streaming performance](docs/benchmark.md) | latency and real-time factor benchmark |
| [Training](docs/training.md) | data, SA2F and AVSM training, ablations; configs in [configs/README.md](configs/README.md) |
| [Evaluation](docs/evaluation.md) | generating test videos, image and lip-sync metrics, mouth-region metrics |

## Repository structure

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

## License

<!-- TODO: choose a license for RenderSync's code and weights and add a LICENSE file -->
The RenderSync source code and pretrained weights are released under the [TODO](LICENSE) license.

Third-party code in `third_party/` keeps its original license and file-level notices (see
[third_party/README.md](third_party/README.md)): GAGAvatar (MIT), the GAGAvatar tracker (CC BY-NC 4.0), DINOv2 (Apache-2.0), PyTorch3D (BSD-3-Clause), the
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
