"""Audio + avatar -> talking-head video.

    python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --audio samples/audio.wav --avatar samples/elon_musk.pt
    python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt --streaming
    python scripts/infer.py ... --pose evaluations/data/GT/driving_params/467.pt     # head + eye pose from tracking

--streaming feeds the audio in 40 ms chunks, as a live system would; the default runs the whole clip at once.
--pose takes the head pose (camera, "transforms") and eye pose (gaze, FLAME 406:412 of "flame_param") from a tracked
video, as evaluation.py --camera gt --gt_eyes ("+GT pose"); expression and jaw still come from the audio. Without it
the avatar is rendered from the neutral front camera. If the tracking is shorter than the audio, its last frame repeats.
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
os.chdir(ROOT)     # checkpoints store paths relative to the repo root

from rendersync.inference import RenderSync, load_audio, write_video  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--sa2f", default="checkpoints/sa2f_la200.ckpt")
p.add_argument("--avsm", default="checkpoints/avsm_la200.ckpt")
p.add_argument("--audio", default="samples/audio.wav")
p.add_argument("--avatar", default="samples/elon_musk.pt")
p.add_argument("--out", default="outputs/output.mp4")
p.add_argument("--streaming", action="store_true")
p.add_argument("--pose", default=None, help="tracking .pt (transforms, flame_param): head + eye pose from it")
args = p.parse_args()

model = RenderSync.load(args.sa2f, avsm_ckpt=args.avsm)
model.set_avatar(args.avatar)

wav = load_audio(args.audio)
motion = model.motion_streaming(wav) if args.streaming else model.motion_offline(wav)   # [T, 112] at 25 fps
camera = None
if args.pose:
    driving = torch.load(args.pose, weights_only=False)
    idx = torch.arange(motion.shape[0]).clamp(max=driving["transforms"].shape[0] - 1)
    camera = driving["transforms"].float()[idx]                                          # head pose [T, 3, 4]
    motion = motion.clone()
    motion[:, 106:112] = driving["flame_param"].float()[idx, 406:412].to(motion)         # eye pose (gaze)
frames = model.render(motion, camera)                                                    # uint8 [T, 512, 512, 3]

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
write_video(args.out, frames, wav)
print(f"saved {frames.shape[0]} frames to {args.out}")
