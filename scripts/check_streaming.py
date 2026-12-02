"""Check that streaming inference gives the same motion as offline inference, and how fast it runs.

    python scripts/check_streaming.py                                     # the three SA2F models on samples/audio.wav
    python scripts/check_streaming.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt

Expected: max |offline - streaming| ~1e-5. A clip can show up to ~0.05 for a few seconds when one audio token sits on
a tie between two codebook entries of the encoder's quantizer: float noise then picks either (offline alone flips
with the clip's padding too), so both results are valid.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
os.chdir(ROOT)

from rendersync.inference import STEP, RenderSync, load_audio  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--sa2f", nargs="+", default=[f"checkpoints/sa2f_la{ms}.ckpt" for ms in (0, 80, 200)])
p.add_argument("--avsm", default=None)
p.add_argument("--audio", default="samples/audio.wav")
args = p.parse_args()

wav = load_audio(args.audio)
for ckpt in args.sa2f:
    model = RenderSync.load(ckpt, avsm_ckpt=args.avsm)
    model.motion_offline(wav)                  # warm-up
    t0 = time.time()
    offline = model.motion_offline(wav)
    t1 = time.time()
    streaming = model.motion_streaming(wav)
    t2 = time.time()
    steps = -(-wav.shape[0] // STEP) + model.delay
    print(f"{os.path.basename(ckpt)}: look-ahead {model.lookahead_ms} ms | max |offline - streaming| "
          f"{(offline - streaming).abs().max().item():.1e} | offline {t1 - t0:.2f} s | "
          f"streaming {(t2 - t1) / steps * 1000:.1f} ms per 40 ms step")
