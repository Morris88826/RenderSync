"""Streaming speed: per-step compute time, real-time factor (RTF) and end-to-end latency.

    python scripts/benchmark.py                                            # the three SA2F models (+ AVSM timing)
    python scripts/benchmark.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt

Streams the clip in 40 ms steps and renders each frame as it comes out, like a live system. Each stage is timed with
CUDA synchronisation, after a warm-up. Reported per model:
  - per-step time of each stage (p50 / p95 / max): encoder, SA2F, AVSM, renderer
  - RTF = processing time / audio duration (< 1 is faster than real time), motion only and with rendering
  - latency = 40 ms (the step's audio must arrive) + look-ahead + p95 compute of one step (motion + render)
Without --avsm, AVSM is timed with untrained weights of the paper architecture (speed does not depend on the weights).
Run on an idle GPU for paper numbers: the GPU and its utilisation are printed first.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
os.chdir(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from rendersync.inference import FPS, STEP, RenderSync, load_audio  # noqa: E402
from rendersync.models import AVSMRefiner  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--sa2f", nargs="+", default=[f"checkpoints/sa2f_la{ms}.ckpt" for ms in (0, 80, 200)])
p.add_argument("--avsm", default=None)
p.add_argument("--audio", default="samples/audio.wav")
p.add_argument("--avatar", default="samples/elon_musk.pt")
p.add_argument("--no_render", action="store_true")
p.add_argument("--warmup_steps", type=int, default=50)
p.add_argument("--threads", type=int, default=1,
               help="PyTorch CPU threads. Keep small: the per-step CPU work is tiny, and many threads can exhaust a "
                    "container CPU quota and stall the process for tens of ms")
args = p.parse_args()
torch.set_num_threads(args.threads)


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


class StageTimer:
    """Times every forward call of a module (CUDA-synchronised) via hooks."""

    def __init__(self, module):
        self.times, self._t0 = [], None
        module.register_forward_pre_hook(lambda *_: setattr(self, "_t0", sync_time()))
        module.register_forward_hook(lambda *_: self.times.append(sync_time() - self._t0))


def stats(ms):
    ms = np.asarray(ms)
    return f"p50 {np.percentile(ms, 50):6.2f}  p95 {np.percentile(ms, 95):6.2f}  max {ms.max():6.2f} ms"


gpu = torch.cuda.current_device()
query = "--query-gpu=name,utilization.gpu,memory.used --format=csv,noheader"
visible = os.environ.get("CUDA_VISIBLE_DEVICES", str(gpu)).split(",")[gpu]
info = subprocess.run(f"nvidia-smi -i {visible} {query}", shell=True, capture_output=True, text=True).stdout.strip()
print(f"GPU {visible}: {info}   (name, utilisation, memory used before the run)")
print(f"CPU threads: {torch.get_num_threads()} (--threads)")
wav = load_audio(args.audio)
duration = wav.shape[0] / 16000
print(f"audio: {args.audio}, {duration:.2f} s\n")

for ckpt in args.sa2f:
    model = RenderSync.load(ckpt, avsm_ckpt=args.avsm)
    note = ""
    if model.refiner is None:     # timing only: the paper AVSM architecture with untrained weights
        avsm_args = yaml.safe_load(open("configs/avsm/la0.yaml"))["model"]["init_args"]["avsm_args"]
        model.refiner = AVSMRefiner(**avsm_args).to(model.device).eval()
        note = " (AVSM untrained, timing only)"
    if not args.no_render:
        model.set_avatar(args.avatar)
    timers = {"encoder": StageTimer(model.encoder), "SA2F": StageTimer(model.sa2f), "AVSM": StageTimer(model.refiner)}
    if not args.no_render:
        timers["render"] = StageTimer(model.renderer)

    # warm-up: a short stream (CUDA kernels, cuDNN autotuning, allocator)
    stream = model.stream()
    for i in range(args.warmup_steps):
        frames = stream.push(wav[i * STEP:(i + 1) * STEP])
        if not args.no_render and frames.shape[0]:
            model.render(frames)
    stream.flush()
    for t in timers.values():
        t.times.clear()

    # measured run: push 40 ms, render the frame that comes out
    step_motion, step_total = [], []
    stream = model.stream()
    n_steps = -(-wav.shape[0] // STEP)
    t_start = sync_time()
    for i in range(n_steps):
        t0 = sync_time()
        frames = stream.push(wav[i * STEP:(i + 1) * STEP])
        t1 = sync_time()
        if not args.no_render and frames.shape[0]:
            model.render(frames)
        t2 = sync_time()
        step_motion.append((t1 - t0) * 1000)
        step_total.append((t2 - t0) * 1000)
    frames = stream.flush()                   # the last `delay` frames
    if not args.no_render and frames.shape[0]:
        model.render(frames)
    total = sync_time() - t_start

    motion_rtf = sum(step_motion) / 1000 / duration
    print(f"{os.path.basename(ckpt)}: look-ahead {model.lookahead_ms} ms, {n_steps} steps{note}")
    for name, t in timers.items():
        print(f"  {name:8s} {stats(np.asarray(t.times) * 1000)}")
    print(f"  {'step':8s} {stats(step_total)}   (one 40 ms step: motion{'' if args.no_render else ' + render'})")
    print(f"  RTF      motion {motion_rtf:.3f}" + ("" if args.no_render else f" | with rendering {total / duration:.3f}"))
    p95 = np.percentile(step_total, 95)
    print(f"  latency  {1000 // FPS} ms chunk + {model.lookahead_ms} ms look-ahead + {p95:.1f} ms compute (p95) "
          f"= {1000 // FPS + model.lookahead_ms + p95:.0f} ms\n")
