"""Generate RenderSync videos for the evaluation set.

    python scripts/evaluation.py --sa2f checkpoints/sa2f_la0.ckpt
    python scripts/evaluation.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt
    python scripts/evaluation.py ... --camera gt --gt_eyes      # +GT pose

Writes one video per clip of metadata.csv to evaluations/data/<method>/, and the timing to metrics.json. Existing
videos are skipped. --camera gt uses the tracked GT camera (head pose) and --gt_eyes the tracked eye pose.
See docs/evaluation.md.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
os.chdir(ROOT)     # checkpoint paths are relative to the repo root

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from rendersync.inference import FPS, RenderSync, load_audio, write_video  # noqa: E402

E = os.path.join(ROOT, "evaluations", "data")


def default_name(args) -> str:
    name = os.path.splitext(os.path.basename(args.sa2f))[0]
    if args.avsm:
        avsm = os.path.splitext(os.path.basename(args.avsm))[0]
        if avsm == "last" or avsm.startswith("epoch="):      # checkpoint inside a run folder
            avsm = os.path.basename(os.path.dirname(os.path.dirname(args.avsm)))
        name += "+" + avsm
    return (name + ("_gtcam" if args.camera == "gt" else "") + ("_gteyes" if args.gt_eyes else "")
            + ("_offline" if args.offline else ""))


@torch.no_grad()
def generate(model: RenderSync, args, audio_path: str, avatar_path: str, driving_path: str, output_path: str) -> dict:
    wav = load_audio(audio_path)
    duration = wav.shape[0] / 16000
    model.set_avatar(avatar_path)
    camera = None
    if args.camera == "gt" or args.gt_eyes:
        driving = torch.load(driving_path, weights_only=False)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    motion = model.motion_offline(wav) if args.offline else model.motion_streaming(wav)     # [T, 112], 25 fps
    if args.camera == "gt" or args.gt_eyes:     # repeat the last tracked frame if needed
        idx = torch.arange(motion.shape[0]).clamp(max=driving["transforms"].shape[0] - 1)
    if args.camera == "gt":
        camera = driving["transforms"].float()[idx]
    if args.gt_eyes:
        motion = motion.clone()
        motion[:, 106:112] = driving["flame_param"].float()[idx, 406:412].to(motion)    # eye pose
    frames = model.render(motion, camera)                                                   # uint8 [T, H, W, 3]
    torch.cuda.synchronize()
    proc_time = time.perf_counter() - t0

    write_video(output_path, frames, wav)
    n = frames.shape[0]
    return {"duration": round(duration, 4), "proc_time": round(proc_time, 4), "rtf": round(proc_time / duration, 4),
            "fps": round(n / proc_time, 2), "num_frames": int(n)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sa2f", default="checkpoints/sa2f_la0.ckpt")
    p.add_argument("--avsm", default=None, help="AVSM (or ablation) checkpoint trained on this SA2F")
    p.add_argument("--camera", choices=["neutral", "gt"], default="neutral")
    p.add_argument("--gt_eyes", action="store_true", help="eye pose (gaze) from the GT tracking, like --camera gt")
    p.add_argument("--offline", action="store_true", help="whole clip at once instead of 40 ms streaming steps")
    p.add_argument("--data_dir", default=os.path.join(E, "GT"))
    p.add_argument("--metadata", default=os.path.join(E, "metadata.csv"))
    p.add_argument("--output_dir", default=None, help=f"default: {E}/<name from the checkpoints>")
    p.add_argument("--overwrite", action="store_true", help="regenerate clips whose video already exists")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    torch.set_num_threads(1)        # see docs/benchmark.md
    output_dir = args.output_dir or os.path.join(E, default_name(args))
    os.makedirs(output_dir, exist_ok=True)
    metrics_path = os.path.join(output_dir, "metrics.json")
    results = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            results = {r["stem"]: r for r in json.load(f)["individual_results"]}

    metadata = pd.read_csv(args.metadata, dtype={"video_id": str})
    model = RenderSync.load(args.sa2f, avsm_ckpt=args.avsm, device=args.device)
    settings = {"sa2f": args.sa2f, "avsm": args.avsm, "lookahead_ms": model.lookahead_ms, "camera": args.camera,
                "gt_eyes": args.gt_eyes,
                "mode": "offline" if args.offline else "streaming"}
    print(f"RenderSync {settings} -> {output_dir}")

    for idx, row in metadata.iterrows():
        video_id = row["video_id"]
        audio_path = os.path.join(args.data_dir, row["audio_path"])
        avatar_path = os.path.splitext(os.path.join(args.data_dir, row["image_path"]))[0] + ".pt"
        driving_path = os.path.join(args.data_dir, row["driving_path"])
        output_path = os.path.join(output_dir, f"{video_id}.mp4")

        if os.path.exists(output_path) and not args.overwrite:
            continue
        needed = [audio_path, avatar_path] + ([driving_path] if args.camera == "gt" or args.gt_eyes else [])
        missing = [f for f in needed if not os.path.exists(f)]
        if missing:
            print(f"[{idx + 1}/{len(metadata)}] skip {video_id}: missing {missing}")
            continue
        try:
            info = generate(model, args, audio_path, avatar_path, driving_path, output_path)
        except Exception as e:      # skip bad clips
            print(f"[{idx + 1}/{len(metadata)}] FAILED {video_id}: {type(e).__name__}: {e}")
            continue
        results[video_id] = {"stem": video_id, **info}
        print(f"[{idx + 1}/{len(metadata)}] {video_id}: {info['num_frames']} frames, {info['duration']:.2f} s audio, "
              f"RTF {info['rtf']:.3f}")

        individual = sorted(results.values(), key=lambda r: r["stem"])
        summary = {k: float(np.mean([r[k] for r in individual])) for k in ("rtf", "fps", "proc_time")}
        with open(metrics_path, "w") as f:
            json.dump({"individual_results": individual, "average": summary, "settings": settings}, f, indent=4)

    print(f"done: {len(results)} clips in {output_dir} ({FPS} fps)")


if __name__ == "__main__":
    main()
