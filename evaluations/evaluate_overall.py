"""Whole-frame evaluation of generated talking-head videos against the GT videos: PSNR, SSIM, LPIPS and lip sync
(LSE-C / LSE-D). For the mouth region alone, aligned per frame, see evaluate_mouth.py.

    python evaluations/evaluate_overall.py                                      # every method folder in evaluations/data/
    python evaluations/evaluate_overall.py --methods ditto sadtalker --max_clips 5
    python evaluations/evaluate_overall.py --summary_only                       # rewrite summary.csv from the per-method csv files

Layout: <root>/GT/videos/<clip>.mp4 (GT video with its audio track; --gt_dir) and <root>/<method>/<clip>.mp4 for
each method (every other folder of <root> with .mp4 files, e.g. ditto/, sadtalker/, sa2f_la0+avsm_la0/, as written by
the evaluation.py scripts), with the same file names. A method's video needs no audio: lip sync is scored against the GT audio of the clip.

Results go to evaluations/results/overall/ (--results; kept out of the data folder, which git ignores): <method>.csv, one row
per clip (clips already there are skipped on a rerun, so delete the file, or rows of it, to re-evaluate), and
summary.csv (mean over clips per method, of every method scored so far, with rtf / fps from <root>/<method>/
metrics.json). "gt" is scored too, for the lip-sync reference: gt.csv.

Metrics
    PSNR, SSIM, LPIPS   per frame, mean per clip, then mean over clips. Full frame, the method's frame resized to the
                        GT size; frame i compared with GT frame i, up to the shorter of the two videos. Same
                        definitions as evaluation/main.py of the research repo: skimage peak_signal_noise_ratio and
                        structural_similarity (data_range 1, defaults), lpips.LPIPS(net="alex"); computed on the GPU.
    LSE-C, LSE-D        SyncNet confidence / min distance (Prajwal et al., Wav2Lip), with syncnet_python
                        (syncnet_v2.model): S3FD face box per frame, boxes median-filtered over 13 frames, crop with
                        crop_scale 0.4 to 224x224, MFCC of the 16 kHz audio, offsets searched over +-15 frames.
                        LSE-C = median - min of the mean distance over offsets, LSE-D = that min; "offset" is the
                        best audio-visual offset in frames (0 = in sync). Differences from syncnet_python's
                        run_pipeline: the crop is not re-encoded to video, and frames without a face take the box
                        interpolated from their neighbours instead of splitting the video into face tracks.
"""
import argparse
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))     # evaluations/
ROOT = os.path.dirname(HERE)                            # repo root (checkpoints/, third_party/)
sys.path[:0] = [ROOT]
os.chdir(ROOT)

import av  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import python_speech_features  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy import signal  # noqa: E402

METRICS = ["psnr", "ssim", "lpips", "lse_c", "lse_d"]
COLUMNS = ["method", "clip", "frames", "frames_gt", "frames_compared", "face_frac", *METRICS, "offset"]
FPS, SAMPLE_RATE = 25, 16000


# ---------------------------------------------------------------------------------------------- I/O
def video_frames(path: str, chunk: int):
    """Yields uint8 BGR [k, H, W, 3] chunks of the video."""
    cap = cv2.VideoCapture(path)
    while True:
        frames = []
        for _ in range(chunk):
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        if frames:
            yield np.stack(frames)
        if len(frames) < chunk:
            break
    cap.release()


def video_audio(path: str) -> np.ndarray:
    """Audio track of a video -> int16 mono 16 kHz (as ffmpeg -ac 1 -acodec pcm_s16le -ar 16000)."""
    with av.open(path) as c:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        out = []
        for frame in c.decode(c.streams.audio[0]):
            out += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        out += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return np.concatenate(out)


# ---------------------------------------------------------------------------------------------- image metrics
def psnr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x, y [N, 3, H, W] in [0, 1] -> [N] (skimage peak_signal_noise_ratio, data_range 1)."""
    mse = ((x.double() - y.double()) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / mse)


def ssim(x: torch.Tensor, y: torch.Tensor, win: int = 7) -> torch.Tensor:
    """x, y [N, 3, H, W] in [0, 1] -> [N]. Same as skimage structural_similarity(channel_axis=-1, data_range=1) with
    its defaults: uniform win x win window, sample covariance, mean over the valid region and the channels."""
    x, y = x.double(), y.double()
    pool = lambda t: F.avg_pool2d(t, win, stride=1)        # noqa: E731  (valid region only = skimage's crop)
    cov_norm = win * win / (win * win - 1)
    ux, uy = pool(x), pool(y)
    vx = cov_norm * (pool(x * x) - ux * ux)
    vy = cov_norm * (pool(y * y) - uy * uy)
    vxy = cov_norm * (pool(x * y) - ux * uy)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    return s.flatten(1).mean(1)


# ---------------------------------------------------------------------------------------------- lip sync
class LSE:
    """LSE-C / LSE-D with syncnet_python's SyncNet."""

    def __init__(self, weights: str, s3fd: str, device: str, batch: int = 32, vshift: int = 15, crop_scale: float = 0.4):
        from third_party.syncnet.face_detection import BoxDetector
        from third_party.syncnet_python.model import S
        self.net = S(num_layers_in_fc_layers=1024)
        self.net.load_state_dict(torch.load(weights, map_location="cpu"))
        self.net = self.net.to(device).eval()
        self.detector = BoxDetector(s3fd, device)
        self.device, self.batch, self.vshift, self.cs = device, batch, vshift, crop_scale
        self.detect_size = 512

    def boxes(self, path: str) -> tuple[np.ndarray | None, float]:
        """-> face box per frame [T, 4] (x1, y1, x2, y2), missing ones interpolated (None if no face at all),
        and the fraction of frames with a detected face."""
        found = []
        for frames in video_frames(path, self.batch):
            scale = min(1.0, self.detect_size / max(frames.shape[1:3]))    # detect at <= 512 px (memory), boxes
            if scale < 1:                                                   # back in the video's pixels
                frames = np.stack([cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for f in frames])
            found += [None if b is None else tuple(v / scale for v in b)
                      for b in self.detector.detect(frames.astype(np.float32))]
        idx = np.array([i for i, b in enumerate(found) if b is not None])
        if len(idx) == 0:
            return None, 0.0
        known = np.array([found[i] for i in idx], dtype=np.float64)
        t = np.arange(len(found))
        return np.stack([np.interp(t, idx, known[:, k]) for k in range(4)], axis=1), len(idx) / len(found)

    def crop_params(self, boxes: np.ndarray):
        """syncnet_python run_pipeline.crop_video: box size / centre, median-filtered over 13 frames."""
        s = np.maximum(boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]) / 2
        y, x = (boxes[:, 1] + boxes[:, 3]) / 2, (boxes[:, 0] + boxes[:, 2]) / 2
        return [signal.medfilt(v, kernel_size=13) for v in (s, x, y)]

    def crop(self, frame: np.ndarray, bs: float, x: float, y: float) -> np.ndarray:
        cs = self.cs
        bsi = int(bs * (1 + 2 * cs))
        frame = np.pad(frame, ((bsi, bsi), (bsi, bsi), (0, 0)), "constant", constant_values=(110, 110))
        my, mx = y + bsi, x + bsi
        face = frame[int(my - bs):int(my + bs * (1 + 2 * cs)), int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]
        return cv2.resize(face, (224, 224))

    @torch.no_grad()
    def score(self, crops: np.ndarray, audio: np.ndarray) -> dict:
        """crops uint8 BGR [T, 224, 224, 3], audio int16 [S] -> {lse_c, lse_d, offset}
        (syncnet_python SyncNetInstance.evaluate)."""
        mfcc = np.stack(list(zip(*python_speech_features.mfcc(audio, SAMPLE_RATE))))      # [13, N] at 100 Hz
        cct = torch.from_numpy(mfcc.astype(np.float32))[None, None]
        n = min(len(crops), len(audio) // 640) - 5
        if n <= 2 * self.vshift:
            return {"lse_c": np.nan, "lse_d": np.nan, "offset": np.nan}
        im_feat, cc_feat = [], []
        for i in range(0, n, self.batch):
            v = range(i, min(n, i + self.batch))
            im = np.stack([crops[j:j + 5] for j in v])                                      # [B, 5, H, W, 3]
            im = torch.from_numpy(im).to(self.device).float().permute(0, 4, 1, 2, 3)        # [B, 3, 5, H, W]
            im_feat.append(self.net.forward_lip(im))
            cc = torch.cat([cct[:, :, :, j * 4:j * 4 + 20] for j in v]).to(self.device)
            cc_feat.append(self.net.forward_aud(cc))
        im_feat, cc_feat = torch.cat(im_feat), torch.cat(cc_feat)
        # calc_pdist: distance of video window i to audio windows i - vshift .. i + vshift
        w = 2 * self.vshift + 1
        cc_pad = F.pad(cc_feat, (0, 0, self.vshift, self.vshift))
        windows = cc_pad.unfold(0, w, 1).permute(0, 2, 1)                                  # [n, w, D]
        dists = (im_feat[:, None] - windows + 1e-6).norm(dim=-1)                            # pairwise_distance eps
        mdist = dists.mean(0)
        minval, minidx = mdist.min(0)
        return {"lse_c": (mdist.median() - minval).item(), "lse_d": minval.item(),
                "offset": int(self.vshift - minidx.item())}


# ---------------------------------------------------------------------------------------------- one video
@torch.no_grad()
def evaluate(pred_path: str, gt_path: str, audio: np.ndarray, lse: LSE, lpips_fn, args, image_metrics=True) -> dict:
    row = {"frames_gt": int(cv2.VideoCapture(gt_path).get(cv2.CAP_PROP_FRAME_COUNT)),
           "frames": int(cv2.VideoCapture(pred_path).get(cv2.CAP_PROP_FRAME_COUNT))}
    boxes, row["face_frac"] = lse.boxes(pred_path)
    params = lse.crop_params(boxes) if boxes is not None else None
    scores = {"psnr": [], "ssim": [], "lpips": []}
    crops = []
    gt_chunks = video_frames(gt_path, args.chunk) if image_metrics else None
    t = 0
    for pred in video_frames(pred_path, args.chunk):
        if params is not None:
            crops += [lse.crop(f, *(p[t + i] for p in params)) for i, f in enumerate(pred)]
        if gt_chunks is not None:
            gt = next(gt_chunks, None)
            if gt is None:
                gt_chunks = None
            else:
                k = min(len(gt), len(pred))
                H, W = gt.shape[1:3]
                p = np.stack([f if f.shape[:2] == (H, W) else cv2.resize(f, (W, H)) for f in pred[:k]])
                x = torch.from_numpy(p[..., ::-1].copy()).to(args.device).permute(0, 3, 1, 2).float() / 255
                y = torch.from_numpy(gt[:k, ..., ::-1].copy()).to(args.device).permute(0, 3, 1, 2).float() / 255
                scores["psnr"] += psnr(x, y).tolist()
                scores["ssim"] += ssim(x, y).tolist()
                scores["lpips"] += lpips_fn(x * 2 - 1, y * 2 - 1).flatten().tolist()
                if len(gt) < len(pred):
                    gt_chunks = None
        t += len(pred)
    if image_metrics:
        row.update({k: float(np.mean(v)) if v else np.nan for k, v in scores.items()})
        row["frames_compared"] = len(scores["psnr"])
    if boxes is not None:
        row.update(lse.score(np.stack(crops), audio))
    else:
        row.update({"lse_c": np.nan, "lse_d": np.nan, "offset": np.nan})
    return row


# ---------------------------------------------------------------------------------------------- main
def method_dir(args, method: str) -> str:
    """The folder of a method's videos and metrics.json ("gt" -> the GT folder)."""
    return os.path.join(args.root, args.gt_dir.split("/")[0] if method == "gt" else method)


def results_csv(args, method: str) -> str:
    """Per-clip rows of a method: <results>/<method>.csv (outside the data folder, which git ignores)."""
    return os.path.join(args.results, method + ".csv")


def load_results(args, methods: list[str]) -> pd.DataFrame:
    """Rows already scored for these methods."""
    dfs = [pd.read_csv(f, dtype={"clip": str}) for m in methods if os.path.exists(f := results_csv(args, m))]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=COLUMNS)


def summarize(df: pd.DataFrame, args) -> pd.DataFrame:
    """Mean over clips per method, with the generation timing (rtf, fps) of the method's metrics.json if there is one."""
    cols = [c for c in METRICS if c in df]
    g = df.groupby("method")
    out = g[cols].mean()
    out.insert(0, "clips", g.size())
    out["offset_abs"] = g["offset"].apply(lambda o: o.abs().mean())
    for m in out.index:
        path = os.path.join(method_dir(args, m), "metrics.json")
        if m != "gt" and os.path.exists(path):
            with open(path) as f:
                avg = json.load(f).get("average", {})
            out.loc[m, "rtf"], out.loc[m, "fps"] = avg.get("rtf", np.nan), avg.get("fps", np.nan)
    order = ["gt"] + sorted(m for m in out.index if m != "gt")
    return out.loc[[m for m in order if m in out.index]].reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.path.join(HERE, "data"), help="folder with one folder per method")
    p.add_argument("--results", default=os.path.join(HERE, "results", "overall"), help="where the scores go")
    p.add_argument("--gt_dir", default="GT/videos", help="GT videos, relative to --root")
    p.add_argument("--methods", nargs="+", default=None, help="method folders (default: all but GT)")
    p.add_argument("--max_clips", type=int, default=None)
    p.add_argument("--chunk", type=int, default=32, help="frames read and scored at a time")
    p.add_argument("--syncnet", default="checkpoints/syncnet/syncnet_v2.model")
    p.add_argument("--s3fd", default="checkpoints/syncnet/s3fd.pth")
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
    summary_path = os.path.join(args.results, "summary.csv")

    if not args.summary_only:
        import lpips
        torch.set_num_threads(4)
        done = load_results(args, ["gt"] + methods)
        done_keys = set(zip(done["method"], done["clip"]))
        todo = [(m, c) for c in clips for m in ["gt"] + methods if (m, c) not in done_keys]
        print(f"{len(clips)} clips, methods: {', '.join(methods)} (+ gt for the lip-sync reference); {len(todo)} to evaluate")

        lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(args.device).eval()
        lse = LSE(args.syncnet, args.s3fd, args.device)
        audio_cache = {}
        t0 = time.time()
        for n, (method, clip) in enumerate(todo):
            gt_path = os.path.join(gt_dir, clip + ".mp4")
            pred_path = gt_path if method == "gt" else os.path.join(args.root, method, clip + ".mp4")
            if not os.path.exists(pred_path):
                print(f"  skip {method}/{clip}: no video")
                continue
            if clip not in audio_cache:
                audio_cache = {clip: video_audio(gt_path)}
            try:
                row = evaluate(pred_path, gt_path, audio_cache[clip], lse, lpips_fn, args, image_metrics=method != "gt")
            except Exception as e:       # unreadable video: report and go on
                print(f"  skip {method}/{clip}: {type(e).__name__}: {e}")
                continue
            row = {"method": method, "clip": clip, **row}
            out_csv = results_csv(args, method)
            pd.DataFrame([row], columns=COLUMNS).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
            eta = (time.time() - t0) / (n + 1) * (len(todo) - n - 1)
            img = "" if method == "gt" else f"PSNR {row['psnr']:.2f} SSIM {row['ssim']:.4f} LPIPS {row['lpips']:.4f} | "
            print(f"  [{n + 1}/{len(todo)}] {method}/{clip}: {row['frames']} frames (GT {row['frames_gt']}) | {img}"
                  f"LSE-C {row['lse_c']:.3f} LSE-D {row['lse_d']:.3f} offset {row['offset']} | ETA {eta / 60:.0f} min")

    # summary of every method scored so far (not only the ones of this run), over the GT clips
    scored = sorted(os.path.splitext(f)[0] for f in os.listdir(args.results) if f.endswith(".csv") and f != "summary.csv")
    df = load_results(args, scored)
    summary = summarize(df[df["clip"].isin(clips)], args)
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
