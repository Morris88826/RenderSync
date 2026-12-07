"""Side-by-side comparison video with a label above each panel.

    python demo/comparison.py --videos outputs/sa2f.mp4 outputs/avsm.mp4 outputs/avsm_eye_fix.mp4 \
        --names "SA2F" "SA2F + AVSM" "AVSM + eye fix" --out outputs/comparison.mp4

Videos are resized to a common height (that of the first one) and trimmed to the shortest. The audio track is taken
from the first video (--audio_from picks another one; -1 for no audio). Frame rate is that of the first video.
"""
import argparse
import os

import cv2
import numpy as np
import torch
import torchvision


def label_bar(text: str, width: int, height: int, scale: float) -> np.ndarray:
    """White text centred on a black bar [height, width, 3] uint8."""
    bar = np.zeros((height, width, 3), np.uint8)
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, max(1, round(2 * scale))
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    while tw > width - 10 and scale > 0.3:            # shrink long names to fit the panel
        scale *= 0.9
        thick = max(1, round(2 * scale))
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    cv2.putText(bar, text, ((width - tw) // 2, (height + th) // 2), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return bar


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--videos", nargs="+", required=True, help="video1 video2 ...")
    p.add_argument("--names", nargs="+", required=True, help="name1 name2 ... (one per video)")
    p.add_argument("--out", default="outputs/comparison.mp4")
    p.add_argument("--audio_from", type=int, default=0, help="index of the video whose audio is kept; -1 = none")
    p.add_argument("--bar", type=int, default=48, help="height of the label bar (px)")
    p.add_argument("--font_scale", type=float, default=1.0)
    p.add_argument("--gap", type=int, default=4, help="black gap between panels (px)")
    args = p.parse_args()
    if len(args.videos) != len(args.names):
        p.error(f"{len(args.videos)} videos but {len(args.names)} names")
    if args.audio_from >= len(args.videos):
        p.error("--audio_from is past the last video")

    clips, audio, audio_fps, fps = [], None, None, None
    for i, path in enumerate(args.videos):
        frames, aframes, info = torchvision.io.read_video(path, pts_unit="sec", output_format="THWC")
        if len(frames) == 0:
            raise RuntimeError(f"no frames in {path}")
        clips.append(frames.numpy())
        fps = fps or info["video_fps"]
        if i == args.audio_from and aframes.numel() > 0:
            audio, audio_fps = aframes, info["audio_fps"]
        print(f"{path}: {len(frames)} frames {tuple(frames.shape[1:3])} @ {info['video_fps']:.2f} fps")

    T = min(len(c) for c in clips)
    H = clips[0].shape[1]
    panels = []
    for clip, name in zip(clips, args.names):
        h, w = clip.shape[1:3]
        if h != H:
            w = round(w * H / h)
            clip = np.stack([cv2.resize(f, (w, H), interpolation=cv2.INTER_AREA) for f in clip[:T]])
        bar = label_bar(name, w, args.bar, args.font_scale)
        panels.append(np.concatenate([np.broadcast_to(bar, (T, *bar.shape)), clip[:T]], axis=1))

    gap = np.zeros((T, H + args.bar, args.gap, 3), np.uint8)
    parts = [panels[0]]
    for panel in panels[1:]:
        parts += [gap, panel] if args.gap > 0 else [panel]
    grid = np.concatenate(parts, axis=2)
    grid = grid[:, : grid.shape[1] // 2 * 2, : grid.shape[2] // 2 * 2]       # H.264 needs even sizes

    kw = {}
    if audio is not None:
        audio = audio[:, : round(T / fps * audio_fps)]
        kw = dict(audio_array=audio.float().numpy(), audio_fps=int(audio_fps), audio_codec="aac")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torchvision.io.write_video(args.out, torch.from_numpy(np.ascontiguousarray(grid)), fps=fps,
                               video_codec="libx264", options={"crf": "18"}, **kw)
    print(f"saved {T} frames {grid.shape[2]}x{grid.shape[1]} to {args.out}")


if __name__ == "__main__":
    main()
