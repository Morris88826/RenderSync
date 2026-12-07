"""Extract k evenly spaced frames from a video.

Example:
    python figures/extract_images.py --video path/to/video.mp4 -k 8 --out_dir figures/frames
"""

import argparse
import os

import cv2
import numpy as np


def get_frame_indices(num_frames: int, k: int, include_last: bool = True) -> list[int]:
    """Return k frame indices spread with equal spacing over [0, num_frames)."""
    if k <= 0:
        raise ValueError("k must be positive")
    if k > num_frames:
        raise ValueError(f"k={k} exceeds number of frames ({num_frames})")
    if k == 1:
        return [0]
    if include_last:
        # first and last frame included, e.g. 100 frames, k=5 -> 0, 25, 50, 74, 99
        return np.linspace(0, num_frames - 1, k).round().astype(int).tolist()
    # fixed stride, last frame may be skipped, e.g. 100 frames, k=5 -> 0, 20, 40, 60, 80
    step = num_frames / k
    return [int(i * step) for i in range(k)]


def read_frames(video_path: str, indices: list[int]) -> list[np.ndarray]:
    """Read the frames at the given indices (sequential decode, so it is frame-accurate)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    wanted = set(indices)
    frames = {}
    idx = 0
    last = max(indices)
    while idx <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            frames[idx] = frame
        idx += 1
    cap.release()

    missing = [i for i in indices if i not in frames]
    if missing:
        raise RuntimeError(f"Could not read frames {missing} from {video_path}")
    return [frames[i] for i in indices]


def count_frames(video_path: str) -> int:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:  # metadata missing / unreliable: count by decoding
        n = 0
        while cap.grab():
            n += 1
    cap.release()
    return n


def main():
    parser = argparse.ArgumentParser(description="Extract k evenly spaced frames from a video.")
    parser.add_argument("--video", required=True, help="Path to the input video.")
    parser.add_argument("-k", type=int, required=True, help="Number of frames to extract.")
    parser.add_argument("--out_dir", default=None,
                        help="Output directory (default: <video_dir>/<video_name>_frames).")
    parser.add_argument("--ext", default="png", choices=["png", "jpg"], help="Image format.")
    parser.add_argument("--exclude_last", action="store_true",
                        help="Use a fixed stride of N/k instead of spanning first-to-last frame.")
    parser.add_argument("--concat", action="store_true",
                        help="Also save all frames side by side in a single strip image.")
    args = parser.parse_args()

    name = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.video)), f"{name}_frames")
    os.makedirs(out_dir, exist_ok=True)

    num_frames = count_frames(args.video)
    indices = get_frame_indices(num_frames, args.k, include_last=not args.exclude_last)
    frames = read_frames(args.video, indices)

    for i, (fidx, frame) in enumerate(zip(indices, frames)):
        path = os.path.join(out_dir, f"{name}_{i:02d}_frame{fidx:05d}.{args.ext}")
        cv2.imwrite(path, frame)

    if args.concat:
        cv2.imwrite(os.path.join(out_dir, f"{name}_strip.{args.ext}"), np.concatenate(frames, axis=1))

    print(f"{num_frames} frames total -> saved {len(frames)} frames {indices} to {out_dir}")


if __name__ == "__main__":
    main()
