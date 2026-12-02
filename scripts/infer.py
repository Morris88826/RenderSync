"""Audio + avatar -> talking-head video.

    python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --audio samples/audio.wav --avatar samples/elon_musk.pt
    python scripts/infer.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt --streaming

--streaming feeds the audio in 40 ms chunks, as a live system would; the default runs the whole clip at once.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
os.chdir(ROOT)     # checkpoints store paths relative to the repo root

from rendersync.inference import RenderSync, load_audio, write_video  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--sa2f", default="checkpoints/sa2f_la0.ckpt")
p.add_argument("--avsm", default=None, help="AVSM checkpoint trained on this SA2F (default: SA2F only)")
p.add_argument("--audio", default="samples/audio.wav")
p.add_argument("--avatar", default="samples/elon_musk.pt")
p.add_argument("--out", default="outputs/output.mp4")
p.add_argument("--streaming", action="store_true")
args = p.parse_args()

model = RenderSync.load(args.sa2f, avsm_ckpt=args.avsm)
model.set_avatar(args.avatar)

wav = load_audio(args.audio)
motion = model.motion_streaming(wav) if args.streaming else model.motion_offline(wav)   # [T, 112] at 25 fps
frames = model.render(motion)                                                            # uint8 [T, 512, 512, 3]

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
write_video(args.out, frames, wav)
print(f"saved {frames.shape[0]} frames to {args.out}")
