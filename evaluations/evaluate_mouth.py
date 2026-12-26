"""Mouth-region PSNR, SSIM and LPIPS on aligned crops.

    python evaluations/evaluate_mouth.py                              # all methods in evaluations/data/
    python evaluations/evaluate_mouth.py --methods ditto sadtalker --max_clips 5
    python evaluations/evaluate_mouth.py --summary_only
    python evaluations/evaluate_mouth.py --methods ditto --max_clips 1 --save_crops

Each frame is aligned to the clip's median GT landmarks with a similarity transform fitted on the eyes and nose, then
all videos are cropped with the same box around the mouth. Out-of-plane head rotation is not corrected.

Scores go to evaluations/results/mouth/. Clips already scored are skipped; delete a method's CSV to re-score it.
Landmarks are cached in <root>/.cache/landmarks/. See docs/evaluation.md.
"""
import argparse
import glob
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

from evaluate_overall import psnr, ssim, video_frames  # noqa: E402  (also puts the repo root on the path / cwd)

METRICS = ["psnr", "ssim", "lpips"]
COLUMNS = ["method", "clip", "frames", "frames_gt", "frames_compared", "face_frac", "face_frac_gt", *METRICS]
STABLE = np.arange(27, 48)          # nose and eyes
MOUTH = np.arange(48, 68)


# landmarks
class Landmarks:
    """68 face landmarks per frame (largest face), cached per video."""

    def __init__(self, device: str, cache_dir: str, batch: int = 16):
        import face_alignment
        self.fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device=device,
                                               face_detector="sfd", flip_input=False)
        self.device, self.cache_dir, self.batch = device, cache_dir, batch

    def __call__(self, path: str, key: str) -> tuple[np.ndarray | None, float]:
        """Landmarks [T, 68, 2] in pixels (None if no face) and the fraction of frames with a face.
        Missing frames are interpolated."""
        cache = os.path.join(self.cache_dir, key + ".npz")
        mtime = os.path.getmtime(path)
        if os.path.exists(cache):
            c = np.load(cache)
            if float(c["mtime"]) == mtime:
                return self.fill(c["lm"])
        lm = self.detect(path)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, lm=lm, mtime=mtime)
        return self.fill(lm)

    @torch.no_grad()
    def detect(self, path: str) -> np.ndarray:
        """[T, 68, 2], NaN where no face was found."""
        out = []
        for frames in video_frames(path, self.batch):
            rgb = torch.from_numpy(frames[..., ::-1].copy()).to(self.device).permute(0, 3, 1, 2).float()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")         # "No faces were detected."
                res = self.fa.get_landmarks_from_batch(rgb, return_bboxes=True)
            lms, _, boxes = res if res is not None and res[0] is not None else ([[]] * len(frames), None, None)
            for i, lm in enumerate(lms):
                if len(lm) == 0:
                    out.append(np.full((68, 2), np.nan, np.float32))
                    continue
                lm = np.asarray(lm, np.float32).reshape(-1, 68, 2)
                k = 0
                if len(lm) > 1 and boxes is not None:   # keep the largest face
                    b = np.asarray(boxes[i])[:len(lm)]
                    k = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))
                out.append(lm[k])
        return np.stack(out)

    @staticmethod
    def fill(lm: np.ndarray) -> tuple[np.ndarray | None, float]:
        found = ~np.isnan(lm[:, 0, 0])
        if not found.any():
            return None, 0.0
        t, idx = np.arange(len(lm)), np.flatnonzero(found)
        flat = lm.reshape(len(lm), -1)
        filled = np.stack([np.interp(t, idx, flat[idx, k]) for k in range(flat.shape[1])], axis=1)
        return filled.reshape(lm.shape).astype(np.float64), float(found.mean())


# alignment
def similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (Umeyama) from src [N, 2] to dst [N, 2], as [2, 3]."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(d.T @ s / len(src))
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / s.var(0).sum()
    A = scale * R
    return np.concatenate([A, (mu_d - A @ mu_s)[:, None]], axis=1)


def crop_transforms(lm: np.ndarray, ref: np.ndarray, box: tuple[float, float, float], size: int, smooth: int):
    """Affine [T, 2, 3] from each video frame to the mouth crop."""
    stable = uniform_filter1d(lm[:, STABLE], size=smooth, axis=0, mode="nearest") if smooth > 1 else lm[:, STABLE]
    cx, cy, side = box
    to_crop = np.array([[size / side, 0, size / 2 - cx * size / side],
                        [0, size / side, size / 2 - cy * size / side],
                        [0, 0, 1]])
    out = []
    for pts in stable:
        M = np.vstack([similarity(pts, ref[STABLE]), [0, 0, 1]])
        out.append((to_crop @ M)[:2])
    return np.stack(out)


def mouth_box(ref: np.ndarray, scale: float) -> tuple[float, float, float]:
    """Square box around the reference mouth: cx, cy, side."""
    m = ref[MOUTH]
    c = (m.min(0) + m.max(0)) / 2
    return float(c[0]), float(c[1]), float(scale * (m[:, 0].max() - m[:, 0].min()))


def crops(path: str, T: np.ndarray, n: int, size: int, chunk: int) -> np.ndarray:
    """First n frames warped with T, uint8 RGB [n, size, size, 3]."""
    out, t = [], 0
    for frames in video_frames(path, chunk):
        for f in frames:
            if t >= n:
                break
            out.append(cv2.warpAffine(f, T[t], (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)[..., ::-1])
            t += 1
        if t >= n:
            break
    return np.stack(out)


# one clip
@torch.no_grad()
def evaluate(method: str, clip: str, pred_path: str, gt_path: str, gt_lm, landmarks: Landmarks, lpips_fn, args) -> dict:
    gt, row = gt_lm
    pred_lm, face_frac = landmarks(pred_path, os.path.join(method, clip))
    row = {**row, "frames": int(cv2.VideoCapture(pred_path).get(cv2.CAP_PROP_FRAME_COUNT)), "face_frac": face_frac}
    if pred_lm is None or gt["lm"] is None:
        return {**row, "frames_compared": 0, **{k: np.nan for k in METRICS}}

    n = min(len(gt["lm"]), len(pred_lm))
    T_pred = crop_transforms(pred_lm[:n], gt["ref"], gt["box"], args.size, args.smooth)
    gt_crops = gt["crops"][:n]
    pred_crops = crops(pred_path, T_pred, n, args.size, args.chunk)
    n = min(len(gt_crops), len(pred_crops))
    if args.save_crops:
        d = os.path.join(args.results, "crops", clip)
        os.makedirs(d, exist_ok=True)
        side = [np.concatenate([g, p], axis=1) for g, p in zip(gt_crops[:n], pred_crops[:n])]
        writer = cv2.VideoWriter(os.path.join(d, f"{method}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25,
                                 (2 * args.size, args.size))
        for f in side:
            writer.write(np.ascontiguousarray(f[..., ::-1]))
        writer.release()

    scores = {k: [] for k in METRICS}
    for i in range(0, n, args.chunk):
        x = torch.from_numpy(pred_crops[i:i + args.chunk]).to(args.device).permute(0, 3, 1, 2).float() / 255
        y = torch.from_numpy(gt_crops[i:i + args.chunk]).to(args.device).permute(0, 3, 1, 2).float() / 255
        scores["psnr"] += psnr(x, y).tolist()
        scores["ssim"] += ssim(x, y).tolist()
        scores["lpips"] += lpips_fn(x * 2 - 1, y * 2 - 1).flatten().tolist()
    return {**row, "frames_compared": n, **{k: float(np.mean(v)) for k, v in scores.items()}}


def prepare_gt(clip: str, gt_path: str, landmarks: Landmarks, args) -> tuple[dict, dict]:
    """GT landmarks, reference shape, crop box and GT crops of a clip."""
    lm, face_frac = landmarks(gt_path, os.path.join("GT", clip))
    row = {"frames_gt": int(cv2.VideoCapture(gt_path).get(cv2.CAP_PROP_FRAME_COUNT)), "face_frac_gt": face_frac}
    if lm is None:
        return {"lm": None}, row
    ref = np.median(lm, axis=0)
    box = mouth_box(ref, args.mouth_scale)
    T = crop_transforms(lm, ref, box, args.size, args.smooth)
    return {"lm": lm, "ref": ref, "box": box, "crops": crops(gt_path, T, len(lm), args.size, args.chunk)}, row


# main
def results_csv(args, method: str) -> str:
    return os.path.join(args.results, method + ".csv")


def load_results(args, methods: list[str]) -> pd.DataFrame:
    dfs = [pd.read_csv(f, dtype={"clip": str}) for m in methods if os.path.exists(f := results_csv(args, m))]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=COLUMNS)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("method")
    out = g[METRICS].mean()
    out.insert(0, "clips", g.size())
    out["face_frac"] = g["face_frac"].mean()
    return out.sort_index().reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.path.join(HERE, "data"), help="folder with one folder per method")
    p.add_argument("--results", default=os.path.join(HERE, "results", "mouth"), help="where the scores go")
    p.add_argument("--gt_dir", default="GT/videos", help="GT videos, relative to --root")
    p.add_argument("--methods", nargs="+", default=None, help="method folders (default: all but GT)")
    p.add_argument("--max_clips", type=int, default=None)
    p.add_argument("--size", type=int, default=128, help="side of the mouth crop in pixels")
    p.add_argument("--mouth_scale", type=float, default=1.7, help="crop side / reference mouth width")
    p.add_argument("--smooth", type=int, default=5, help="frames over which the eye / nose landmarks are averaged")
    p.add_argument("--chunk", type=int, default=32, help="frames read and scored at a time")
    p.add_argument("--save_crops", action="store_true", help="write GT | method crop videos to <results>/crops/<clip>/")
    p.add_argument("--device", default="cuda")
    p.add_argument("--summary_only", action="store_true", help="write / print the summary of the scored rows and exit")
    args = p.parse_args()

    gt_top = args.gt_dir.split("/")[0]
    methods = args.methods or sorted(d for d in os.listdir(args.root)
                                     if d != gt_top and glob.glob(os.path.join(args.root, d, "*.mp4")))
    gt_dir = os.path.join(args.root, args.gt_dir)
    clips = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(gt_dir, "*.mp4")))
    clips = clips[:args.max_clips]
    os.makedirs(args.results, exist_ok=True)

    if not args.summary_only:
        import lpips
        torch.set_num_threads(4)
        done = load_results(args, methods)
        done_keys = set(zip(done["method"], done["clip"]))
        todo = [(m, c) for c in clips for m in methods
                if (m, c) not in done_keys and os.path.exists(os.path.join(args.root, m, c + ".mp4"))]
        print(f"{len(clips)} clips, methods: {', '.join(methods)}; {len(todo)} to evaluate")

        lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(args.device).eval()
        landmarks = Landmarks(args.device, os.path.join(args.root, ".cache", "landmarks"))
        gt_cache = {}
        t0 = time.time()
        for n, (method, clip) in enumerate(todo):
            gt_path = os.path.join(gt_dir, clip + ".mp4")
            pred_path = os.path.join(args.root, method, clip + ".mp4")
            try:
                if clip not in gt_cache:
                    gt_cache = {clip: prepare_gt(clip, gt_path, landmarks, args)}
                row = evaluate(method, clip, pred_path, gt_path, gt_cache[clip], landmarks, lpips_fn, args)
            except Exception as e:       # skip unreadable videos
                print(f"  skip {method}/{clip}: {type(e).__name__}: {e}")
                continue
            row = {"method": method, "clip": clip, **row}
            out_csv = results_csv(args, method)
            pd.DataFrame([row], columns=COLUMNS).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
            eta = (time.time() - t0) / (n + 1) * (len(todo) - n - 1)
            print(f"  [{n + 1}/{len(todo)}] {method}/{clip}: {row['frames_compared']} frames, face {row['face_frac']:.2f} | "
                  f"PSNR {row['psnr']:.2f} SSIM {row['ssim']:.4f} LPIPS {row['lpips']:.4f} | ETA {eta / 60:.0f} min")

    scored = sorted(os.path.splitext(f)[0] for f in os.listdir(args.results) if f.endswith(".csv") and f != "summary.csv")
    df = load_results(args, scored)
    summary = summarize(df[df["clip"].isin(clips)])
    summary.to_csv(os.path.join(args.results, "summary.csv"), index=False)
    print(summary.to_string(index=False, float_format="{:.2f}".format))


if __name__ == "__main__":
    main()
