"""Streaming speed: setup time, per-step compute time, real-time factor (RTF) and latency (first frame and steady state).

    python scripts/benchmark.py                                            # the three SA2F models (+ AVSM timing)
    python scripts/benchmark.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt

Streams the clip in 40 ms steps and renders each frame as it comes out, like a live system. Each stage is timed with
CUDA synchronisation. Reported per model:
  - setup (one-time, before any audio): model loading; renderer loading + avatar encoding; avatar encoding alone
    (switching avatars). The first model of a run also pays the process-wide CUDA / cuDNN initialisation, in its
    setup and cold stream: benchmark one model per run (--sa2f X) for its true cold numbers.
  - cold stream: the first stream right after setup, with no warm-up (CUDA kernels, cuDNN autotuning and the memory
    allocator are initialised on the fly): compute of its first steps and its first-frame latency
  - per-step time of each stage on a warm stream (p50 / p95 / max): encoder, SA2F, AVSM, renderer
  - RTF = processing time / audio duration (< 1 is faster than real time), motion only and with rendering
  - latency, from a real-time replay of the measured step times: step k can start when its audio has arrived
    ((k + 1) x 40 ms) and the previous step is done; frame i is shown when step i + delay finishes. Latency of frame i
    = that time - i x 40 ms (the start of the frame's audio), so it includes the 40 ms chunk, the look-ahead
    (delay x 40 ms), the compute (audio encoder, SA2F, AVSM, rendering) and any queueing behind a slow step.
    First-frame latency is frame 0's; steady state is the p50 / p95 over all frames. If the step time exceeds
    40 ms on average (RTF > 1), frames queue up and the latency grows over the clip. The closed-form bound
    40 ms + look-ahead + p95 step compute is printed too.
Not included: audio capture / playback buffers of the sound device, video encoding and display, network transport.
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

def realtime_latency(step_ms: list[float], delay: int) -> np.ndarray:
    """Replays measured step times in real time -> latency (ms) of each output frame (see the docstring)."""
    step = 1000 / FPS
    finish, lat = 0.0, []
    for k, c in enumerate(step_ms):
        finish = max((k + 1) * step, finish) + c        # waits for its 40 ms of audio and for the previous step
        if k >= delay:
            lat.append(finish - (k - delay) * step)
    return np.asarray(lat)


def run_stream(model, n_steps: int, render: bool) -> list[float]:
    """A fresh stream: push 40 ms, render the frame that comes out. -> compute time (ms) of each step."""
    out = []
    stream = model.stream()
    for i in range(n_steps):
        t0 = sync_time()
        frames = stream.push(wav[i * STEP:(i + 1) * STEP])
        if render and frames.shape[0]:
            model.render(frames)
        out.append((sync_time() - t0) * 1000)
    stream.flush()
    return out


for ckpt in args.sa2f:
    # ---- setup (one-time)
    t0 = sync_time()
    model = RenderSync.load(ckpt, avsm_ckpt=args.avsm)
    t_load = sync_time() - t0
    note = ""
    if model.refiner is None:     # timing only: the paper AVSM architecture with untrained weights
        avsm_args = yaml.safe_load(open("configs/avsm/la0.yaml"))["model"]["init_args"]["avsm_args"]
        model.refiner = AVSMRefiner(**avsm_args).to(model.device).eval()
        note = " (AVSM untrained, timing only)"
    render = not args.no_render
    if render:
        t0 = sync_time()
        model.set_avatar(args.avatar)          # loads the renderer, then encodes the avatar
        t_avatar_first = sync_time() - t0
        t0 = sync_time()
        model.set_avatar(args.avatar)          # avatar encoding alone
        t_avatar = sync_time() - t0
    n_steps = -(-wav.shape[0] // STEP)
    d = model.delay

    # ---- cold stream: right after setup, no warm-up
    cold = run_stream(model, min(n_steps, d + 25), render)
    cold_first = realtime_latency(cold, d)[0]

    timers = {"encoder": StageTimer(model.encoder), "SA2F": StageTimer(model.sa2f), "AVSM": StageTimer(model.refiner)}
    if render:
        timers["render"] = StageTimer(model.renderer)

    # ---- warm-up: a short stream (CUDA kernels, cuDNN autotuning, allocator)
    run_stream(model, args.warmup_steps, render)
    for t in timers.values():
        t.times.clear()

    # ---- measured run on a warm stream: motion and total time per step, total time for RTF
    step_motion, step_total = [], []
    stream = model.stream()
    t_start = sync_time()
    for i in range(n_steps):
        t0 = sync_time()
        frames = stream.push(wav[i * STEP:(i + 1) * STEP])
        t1 = sync_time()
        if render and frames.shape[0]:
            model.render(frames)
        t2 = sync_time()
        step_motion.append((t1 - t0) * 1000)
        step_total.append((t2 - t0) * 1000)
    frames = stream.flush()                   # the last `delay` frames
    if render and frames.shape[0]:
        model.render(frames)
    total = sync_time() - t_start
    lat = realtime_latency(step_total, d)

    motion_rtf = sum(step_motion) / 1000 / duration
    print(f"{os.path.basename(ckpt)}: look-ahead {model.lookahead_ms} ms, {n_steps} steps{note}")
    print(f"  setup    model load {t_load:.2f} s" + ("" if not render else
          f" | renderer load + avatar {t_avatar_first:.2f} s | avatar alone {t_avatar * 1000:.0f} ms") + "  (one-time)")
    print(f"  cold     first steps {', '.join(f'{c:.0f}' for c in cold[:d + 3])} ms | first frame at {cold_first:.0f} ms"
          "  (first stream after setup, no warm-up)")
    for name, t in timers.items():
        print(f"  {name:8s} {stats(np.asarray(t.times) * 1000)}")
    print(f"  step     {stats(step_total)}   (one 40 ms step: motion{'' if not render else ' + render'})")
    print(f"  RTF      motion {motion_rtf:.3f}" + ("" if not render else f" | with rendering {total / duration:.3f}"))
    p95 = np.percentile(step_total, 95)
    print(f"  latency  first frame {lat[0]:.0f} ms | steady state p50 {np.percentile(lat, 50):.0f} / "
          f"p95 {np.percentile(lat, 95):.0f} / max {lat.max():.0f} ms  (real-time replay, warm stream)")
    print(f"           bound: {1000 // FPS} ms chunk + {model.lookahead_ms} ms look-ahead + {p95:.1f} ms compute (p95) "
          f"= {1000 // FPS + model.lookahead_ms + p95:.0f} ms\n")
