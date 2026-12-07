# Inference

## Command line

```bash
# SA2F only, whole clip at once
python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --audio samples/audio.wav --avatar samples/elon_musk.pt

# SA2F + AVSM, audio fed in 40 ms chunks as in a live system
python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt --streaming
```

| Option | Default | Meaning |
|---|---|---|
| `--sa2f` | `checkpoints/sa2f_la0.ckpt` | SA2F model; its look-ahead (0 / 80 / 200 ms) is stored in the checkpoint |
| `--avsm` | none | AVSM trained on the same SA2F; without it the SA2F motion is rendered directly |
| `--audio` | `samples/audio.wav` | speech, resampled to 16 kHz mono |
| `--avatar` | `samples/elon_musk.pt` | tracked reference photo (see below) |
| `--out` | `outputs/output.mp4` | output video, with the input audio |
| `--streaming` | off | compute the motion chunk by chunk; gives the same motion as the default whole-clip mode |
| `--pose` | none | tracking file (`transforms`, `flame_param`) whose head and eye pose replace the predicted ones |
| `--still` | off | with `--pose`: take only the eye pose; the head stays on the front camera |

By default the avatar is rendered from a fixed frontal camera, and head rotation comes from the model. `--pose` takes
the per-frame camera (head pose) and the eye pose (gaze, FLAME 406:412) from a tracked video, as the "+GT pose"
setting of the paper; expression and jaw still come from the audio. `--still` takes only the eye pose and keeps the
fixed frontal camera, so the head does not move. If the tracking is shorter than the audio, its
last frame is repeated.

```bash
python scripts/infer.py --sa2f checkpoints/sa2f_la200.ckpt --avsm checkpoints/avsm_la200.ckpt --streaming \
    --audio evaluations/data/GT/audios/467.wav --avatar evaluations/data/GT/images/467.pt \
    --pose evaluations/data/GT/driving_params/467.pt
```

## Multiple views

The motion is explicit FLAME, so the same frames can be rendered from any camera. `scripts/infer_multiview.py` takes
the same options as `infer.py` and writes the views side by side:

```bash
python scripts/infer_multiview.py --audio samples/audio.wav --avatar samples/elon_musk.pt           # 5 views
python scripts/infer_multiview.py ... --views "0,0|0,30|0,-30" --separate                           # + one video per view
```

A view is `elevation,azimuth` in degrees around the frontal camera (`0,0`): azimuth ±30 shows the two sides of the
face, elevation +25 looks from below and −25 from above. `--distance` (default 10) moves the camera closer or further.

## Avatars

An avatar is a tracked reference photo stored as a `.pt` file: the 512×512 head crop (`image`), its FLAME fit
(`shapecode`, `expcode`, `posecode`, `eyecode`) and camera (`transform_matrix`). `samples/` contains a demo avatar
(`elon_musk.pt`) and more in `samples/images/`.

To make one from your own photo, track it with GAGAvatar's image tracker:

```bash
python scripts/track_image.py --image photo.jpg                            # -> outputs/avatars/
python scripts/track_image.py --image photos/ --out_dir samples/images     # every .jpg / .png in a folder
```

Each image gives `<name>.pt` (the avatar), `<name>.png` (the matted crop the avatar is built from) and
`<name>_vis.png` (the fitted FLAME mesh over the crop: check it before using the avatar). `--no_matting` keeps the
background.

Use a sharp, roughly frontal photo with the whole head visible, eyes open and mouth closed: the avatar keeps this
appearance, and the motion is applied on top of it.

The tracker needs `checkpoints/tracker/` and `checkpoints/flame/FLAME_with_eye.pt`. Its matting network also loads
`facebook/mask2former-swin-tiny-coco-instance` from Hugging Face, which is downloaded automatically on first use
(about 200 MB; set `HF_HOME` to use a shared cache on machines without internet).

## Python API

Streaming, as audio arrives in real time:

```python
import sys; sys.path[:0] = ["src", "."]
import torch
from rendersync.inference import RenderSync

torch.set_num_threads(1)                 # see "CPU threads" in benchmark.md

model = RenderSync.load("checkpoints/sa2f_la0.ckpt", avsm_ckpt="checkpoints/avsm_la0.ckpt")
model.set_avatar("samples/elon_musk.pt")

stream = model.stream()
for chunk in mic_chunks:                 # 16 kHz mono samples, any chunk size
    motion = stream.push(chunk)          # FLAME frames ready so far, [n, 112] at 25 fps
    if motion.shape[0]:
        frames = model.render(motion)    # uint8 [n, 512, 512, 3]
motion = stream.flush()                  # end of speech: remaining frames
```

For a complete clip, use `model.motion_offline(wav)` or `model.motion_streaming(wav)`, then
`model.render(motion, camera=None)`; `camera` [T, 3, 4] renders from a given camera per frame instead of the frontal
one.

The 112 motion values per frame are FLAME expression (0:100), head rotation (100:103), jaw (103:106) and eye pose
(106:112).
