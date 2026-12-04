"""Generate RenderSync videos for the evaluation set (as the baselines' evaluation.py: one video per clip of
metadata.csv, then score them all with evaluations/evaluate_overall.py and evaluate_mouth.py).

    python scripts/evaluation.py --sa2f checkpoints/sa2f_la0.ckpt                                  # -> evaluations/data/sa2f_la0
    python scripts/evaluation.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt # -> evaluations/data/sa2f_la0+avsm_la0
    python scripts/evaluation.py ... --camera gt                                                    # -> ..._gtcam

Each clip: <data_dir>/<audio_path> drives the tracked avatar <data_dir>/<image_path with .pt> ->
<output_dir>/<video_id>.mp4 (with the input audio). Motion is computed in streaming mode (40 ms steps, as live; the
same motion as --offline, see scripts/check_streaming.py). Clips whose video already exists are skipped.

Camera: --camera neutral (default) renders from the front camera, head rotation from the model, as the baselines get
no GT head pose; --camera gt uses the GT video's tracked camera (<data_dir>/<driving_path>, "transforms"), the old
"gtrot" setting. --gt_eyes also takes the eye pose (gaze, FLAME 406:412) from the GT tracking ("flame_param");
blinks cannot be taken this way, as FLAME encodes them in the expression together with the mouth.

Timing per clip goes to <output_dir>/metrics.json (same fields as the baselines): proc_time from the audio to the last
rendered frame (motion + rendering, without writing the video), rtf = proc_time / duration, fps = num_frames / proc_time.
For the per-step streaming latency and RTF, use scripts/benchmark.py.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
os.chdir(ROOT)     # checkpoints store paths relative to the repo root

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from rendersync.inference import FPS, RenderSync, load_audio, write_video  # noqa: E402

E = os.path.join(ROOT, "evaluations", "data")


def default_name(args) -> str:
    name = os.path.splitext(os.path.basename(args.sa2f))[0]
    if args.avsm:
        avsm = os.path.splitext(os.path.basename(args.avsm))[0]
        if avsm == "last" or avsm.startswith("epoch="):      # logs/RenderSync/<run id>/checkpoints/<best>.ckpt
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
    if args.camera == "gt" or args.gt_eyes:     # the motion may be a frame longer than the tracking: repeat its last
        idx = torch.arange(motion.shape[0]).clamp(max=driving["transforms"].shape[0] - 1)
    if args.camera == "gt":
        camera = driving["transforms"].float()[idx]
    if args.gt_eyes:
        motion = motion.clone()
        motion[:, 106:112] = driving["flame_param"].float()[idx, 406:412].to(motion)    # eye pose (gaze) from GT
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

    torch.set_num_threads(1)        # see README, "Streaming performance"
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
        avatar_path = os.path.splitext(os.path.join(args.data_dir, row["image_path"]))[0] + ".pt"   # tracked avatar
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
        except Exception as e:      # one bad clip should not stop the run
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
