"""Jitter of the predicted jaw motion, relative to the GT tracking.

    python evaluations/evaluate_smoothness.py
    python evaluations/evaluate_smoothness.py --models checkpoints/sa2f_la200.ckpt+checkpoints/avsm_la200.ckpt
    python evaluations/evaluate_smoothness.py --compare sa2f_la80+avsm_la80 sa2f_la200+avsm_la200

jitter = mean |x[t+1] - 2 x[t] + x[t-1]| of the predicted jaw pose, divided by the same value for the GT.
1 is as smooth as the GT, above 1 is jerkier and below 1 is smoother.

Scores go to evaluations/results/smoothness/. Clips already scored are skipped; delete a method's CSV to re-score it.
--compare A B runs a paired Wilcoxon test on the common clips.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
os.chdir(ROOT)     # checkpoint paths are relative to the repo root

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from rendersync.inference import RenderSync, load_audio  # noqa: E402

JAW = slice(403 - 300, 406 - 300)       # jaw pose, motion is FLAME 300:412
DEFAULT_MODELS = [f"checkpoints/sa2f_la{la}.ckpt" + (f"+checkpoints/avsm_la{la}.ckpt" if avsm else "")
                  for la in (0, 80, 200) for avsm in (False, True)]


def method_name(spec: str) -> str:
    return "+".join(os.path.splitext(os.path.basename(p))[0] for p in spec.split("+"))


def accel(x: np.ndarray) -> float:
    return float(np.abs(np.diff(x, n=2, axis=0)).mean())


def score_method(spec: str, meta: pd.DataFrame, gt: dict, args) -> pd.DataFrame:
    sa2f, *avsm = spec.split("+")
    path = os.path.join(args.results, method_name(spec) + ".csv")
    done = pd.read_csv(path, dtype={"clip": str}) if os.path.exists(path) else pd.DataFrame(columns=["clip"])
    todo = [r for r in meta.itertuples() if r.video_id not in set(done["clip"])]
    if not todo:
        return done
    model = RenderSync.load(sa2f, avsm[0] if avsm else None, device=args.device)
    rows = []
    for r in todo:
        pred = model.motion_offline(load_audio(os.path.join(args.data_dir, r.audio_path))).float().cpu().numpy()
        ref = gt[r.video_id]
        n = min(len(pred), len(ref))
        rows.append({"method": method_name(spec), "clip": r.video_id, "frames": n,
                     "jitter": accel(pred[:n, JAW]) / accel(ref[:n, JAW])})
    del model
    torch.cuda.empty_cache()
    df = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if len(done) else pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="SA2F checkpoint, or SA2F+AVSM checkpoints")
    p.add_argument("--data_dir", default=os.path.join(HERE, "data", "GT"))
    p.add_argument("--metadata", default=os.path.join(HERE, "data", "metadata.csv"))
    p.add_argument("--results", default=os.path.join(HERE, "results", "smoothness"))
    p.add_argument("--max_clips", type=int, default=None)
    p.add_argument("--compare", nargs=2, metavar=("A", "B"), help="paired Wilcoxon test of method B against A")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    os.makedirs(args.results, exist_ok=True)

    meta = pd.read_csv(args.metadata, dtype=str)[:args.max_clips]
    gt = {r.video_id: torch.load(os.path.join(args.data_dir, r.driving_path), weights_only=False)["flame_param"]
          [:, 300:].float().numpy() for r in meta.itertuples()}
    for spec in args.models:
        score_method(spec, meta, gt, args)
        print("scored", method_name(spec), flush=True)

    # summary over all methods scored so far
    files = sorted(f for f in os.listdir(args.results) if f.endswith(".csv") and f != "summary.csv")
    df = pd.concat([pd.read_csv(os.path.join(args.results, f), dtype={"clip": str}) for f in files])
    df = df[df["clip"].isin(meta["video_id"])]
    summary = df.groupby("method").agg(clips=("clip", "size"), jitter=("jitter", "mean"),
                                       jitter_median=("jitter", "median")).reset_index()
    summary.to_csv(os.path.join(args.results, "summary.csv"), index=False)
    print(summary.to_string(index=False, float_format="{:.3f}".format))

    if args.compare:
        a, b = (df[df["method"] == m].set_index("clip")["jitter"] for m in args.compare)
        a, b = a.align(b, join="inner")
        print(f"{args.compare[1]} vs {args.compare[0]}: mean {b.mean():.3f} vs {a.mean():.3f}, lower on "
              f"{(b < a).mean():.0%} of {len(a)} clips, Wilcoxon p = {wilcoxon(a, b).pvalue:.2g}")


if __name__ == "__main__":
    main()
