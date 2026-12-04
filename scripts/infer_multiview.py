"""Audio + avatar -> talking-head video seen from several cameras at once (views side by side).

    python scripts/infer_multiview.py --audio samples/audio.wav --avatar samples/elon_musk.pt
    python scripts/infer_multiview.py ... --views "0,0|0,30|0,-30"              # front + two side views
    python scripts/infer_multiview.py ... --separate                           # also one video per view

The motion is predicted once from the audio (as scripts/infer.py) and rendered from each camera, so every view shows
the same frame. A view is "elevation,azimuth" in degrees: the camera orbits the head at --distance, starting from the
frontal camera of infer.py (0,0); azimuth turns it around the vertical axis (+-30: the two sides of the face),
elevation around the horizontal one (+25: from below, -25: from above). Default views: front, azimuth +-30,
elevation +-25. Beyond about 45 degrees the single-image avatar has little to show and gets blurry.

Output: <out> with the views left to right in --views order (+ the audio), and with --separate also
<out stem>_e<elev>_a<azim>.mp4 per view.
"""
import argparse
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
os.chdir(ROOT)     # checkpoints store paths relative to the repo root

from rendersync.inference import RenderSync, load_audio, write_video  # noqa: E402

DEFAULT_VIEWS = "0,0|0,30|0,-30|25,0|-25,0"


def orbit_camera(elev: float, azim: float, distance: float = 10.0) -> torch.Tensor:
    """Camera [3, 4] rotated by azim (about y) and elev (about x) from the frontal camera, as GAGAvatar's
    multi-view demo. (0, 0) is rendersync.inference.neutral_camera()."""
    e, a = math.radians(elev), math.radians(azim)
    rot_y = torch.tensor([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rot_x = torch.tensor([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]])
    cam = torch.zeros(3, 4)
    cam[:, :3] = rot_y @ rot_x
    cam[0, 0] *= -1.0                       # GAGAvatar's camera convention (flipped x and z)
    cam[2, 2] *= -1.0
    cam[2, 3] = distance
    return cam


def parse_views(text: str) -> list[tuple[float, float]]:
    return [tuple(float(x) for x in v.split(",")) for v in text.split("|") if v.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sa2f", default="checkpoints/sa2f_la200.ckpt")
    p.add_argument("--avsm", default="checkpoints/avsm_la200.ckpt", help="AVSM checkpoint trained on this SA2F")
    p.add_argument("--audio", default="samples/videos/007/audio.wav")
    p.add_argument("--avatar", default="samples/images/007.pt")
    p.add_argument("--out", default="outputs/multiview.mp4")
    p.add_argument("--streaming", action="store_true")
    p.add_argument("--views", default=DEFAULT_VIEWS, help='"elev,azim|elev,azim|..." in degrees')
    p.add_argument("--distance", type=float, default=10.0, help="camera distance (10 = infer.py's frontal camera)")
    p.add_argument("--separate", action="store_true", help="also save each view as its own video")
    args = p.parse_args()

    views = parse_views(args.views)
    assert views and all(len(v) == 2 for v in views), f'--views must look like "0,0|0,30", got {args.views!r}'

    model = RenderSync.load(args.sa2f, avsm_ckpt=args.avsm)
    model.set_avatar(args.avatar)
    wav = load_audio(args.audio)
    motion = model.motion_streaming(wav) if args.streaming else model.motion_offline(wav)     # [T, 112] at 25 fps
    T = motion.shape[0]

    rendered = []
    for elev, azim in views:
        camera = orbit_camera(elev, azim, args.distance)[None].expand(T, -1, -1)
        rendered.append(model.render(motion, camera))                                        # uint8 [T, H, W, 3]
        print(f"view elev {elev:g}, azim {azim:g}: {T} frames")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_video(args.out, torch.cat(rendered, dim=2), wav)                                  # views left to right
    print(f"saved {len(views)} views x {T} frames to {args.out}")
    if args.separate:
        stem = os.path.splitext(args.out)[0]
        for (elev, azim), frames in zip(views, rendered):
            path = f"{stem}_e{elev:g}_a{azim:g}.mp4"
            write_video(path, frames, wav)
            print(f"  {path}")


if __name__ == "__main__":
    main()
