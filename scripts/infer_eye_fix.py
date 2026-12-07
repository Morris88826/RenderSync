"""Audio + avatar -> talking-head video, with AVSM's expression correction projected off the eye region.

    python scripts/infer_eye_fix.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt \
        --audio samples/audio.wav --avatar samples/elon_musk.pt --out outputs/output_eye_fix.mp4

Same options as scripts/infer.py (--streaming, --pose, --still), plus the projection settings below.

Why. AVSM corrects the 100 FLAME expression values of each frame. FLAME expression components are global, so a
correction meant for the mouth also moves the eyelids; with the trained checkpoints this narrows the eyelid opening by
~11% (lids over the irises: half-closed eyes / odd gaze). Eye pose itself is not changed by AVSM.

Fix (after training, no retraining). FLAME expression is linear, so the eye / brow displacement caused by a correction d
is d^T G d, with G the 100 x 100 eye-region Gram matrix (rendersync.training.avsm.eye_region_gram). Its eigenvectors
split expression space into directions that move the eye region and directions that leave it (almost) still. The
correction is projected onto the latter:

    d = expr_avsm - expr_sa2f;   expr = expr_sa2f + d @ P,   P = U_k U_k^T over eigenvectors with eigenvalue < tol x max

The eyes stay as SA2F made them. Most of the mouth correction is kept, but not all of it (part of it lies along
eye-moving directions), so the lip sync can differ from plain AVSM. Jaw (103:106) is not touched by the projection.
For v1 checkpoints only: v2 AVSMs (configs/avsm/la*_v2.yaml) have this projection built in; use scripts/infer.py.
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
os.chdir(ROOT)     # checkpoints store paths relative to the repo root

from rendersync.inference import RenderSync, load_audio, write_video  # noqa: E402
from rendersync.training.avsm import eye_null_projector  # noqa: E402

FLAME = "checkpoints/flame/FLAME_with_eye.pt"


def motion(model: RenderSync, wav: torch.Tensor, streaming: bool) -> torch.Tensor:
    return model.motion_streaming(wav) if streaming else model.motion_offline(wav)


p = argparse.ArgumentParser()
p.add_argument("--sa2f", default="checkpoints/sa2f_la200.ckpt")
p.add_argument("--avsm", default="checkpoints/avsm_la200.ckpt")
p.add_argument("--audio", default="samples/audio.wav")
p.add_argument("--avatar", default="samples/elon_musk.pt")
p.add_argument("--out", default="outputs/output_eye_fix.mp4")
p.add_argument("--streaming", action="store_true")
p.add_argument("--pose", default=None, help="tracking .pt (transforms, flame_param): head + eye pose from it")
p.add_argument("--still", action="store_true", help="with --pose: eye pose only, keep the neutral front camera")
p.add_argument("--eye_radius", type=float, default=0.02, help="eye / brow region: vertices within this (m) of landmarks")
p.add_argument("--eye_tol", type=float, default=1e-3,
               help="keep directions whose eye-region gain is below this fraction of the largest; smaller = stricter")
args = p.parse_args()
if args.still and not args.pose:
    p.error("--still needs --pose")
if not args.avsm:
    p.error("--avsm is required: the projection acts on the AVSM correction")

model = RenderSync.load(args.sa2f, avsm_ckpt=args.avsm)
if getattr(model.refiner, "eye_null", False):
    p.error(f"{args.avsm} is a v2 AVSM (eye projection built in): use scripts/infer.py")
model.set_avatar(args.avatar)
P, n_keep = eye_null_projector(FLAME, args.eye_radius, args.eye_tol)
print(f"eye-region projection: keeping {n_keep} / 100 expression directions")

wav = load_audio(args.audio)
refined = motion(model, wav, args.streaming)                                   # SA2F + AVSM   [T, 112]
refiner, model.refiner = model.refiner, None
coarse = motion(model, wav, args.streaming)                                    # SA2F only     [T, 112]
model.refiner = refiner

delta = refined[:, :100] - coarse[:, :100]
out = refined.clone()
out[:, :100] = coarse[:, :100] + delta @ P.to(delta)                           # expression: eye part removed
kept = (delta @ P.to(delta)).norm() / delta.norm().clamp(min=1e-8)
print(f"kept {kept:.1%} of the expression correction (norm)")

camera = None
if args.pose:
    driving = torch.load(args.pose, weights_only=False)
    idx = torch.arange(out.shape[0]).clamp(max=driving["flame_param"].shape[0] - 1)
    if not args.still:
        camera = driving["transforms"].float()[idx]                            # head pose [T, 3, 4]
    out[:, 106:112] = driving["flame_param"].float()[idx, 406:412].to(out)     # eye pose (gaze)
frames = model.render(out, camera)                                             # uint8 [T, 512, 512, 3]

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
write_video(args.out, frames, wav)
print(f"saved {frames.shape[0]} frames to {args.out}")
