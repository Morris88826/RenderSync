# Streaming performance

```bash
python scripts/benchmark.py                                                       # the three SA2F models
python scripts/benchmark.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt
```

The benchmark reports:

- **Setup** (one-time): model loading and avatar encoding.
- **Step compute**: the time of each stage per 40 ms audio step (audio encoder, SA2F, AVSM, renderer).
- **RTF** (real-time factor): processing time / audio duration, for the motion alone and with rendering. Below 1 is
  faster than real time.
- **Latency**: from the arrival of a frame's audio to its rendered output, for the first frame and in steady state.
  It covers the 40 ms audio chunk, the look-ahead and all computation including rendering; it excludes sound-device
  buffering, video encoding and display.

Run one model per call for cold-start numbers.

## Results

One RTX 4090, 512×512, 25 fps. Latency and compute are p95 over frames.

| Model | Look-ahead | Step compute | RTF (motion / + render) | Latency |
|---|---:|---:|---:|---:|
| SA2F la0 + AVSM | 0 ms | 31.6 ms | 0.41 / 0.79 | 72 ms |
| SA2F la80 + AVSM | 80 ms | 32.5 ms | 0.42 / 0.80 | 154 ms |
| SA2F la200 + AVSM | 200 ms | 31.8 ms | 0.42 / 0.80 | 272 ms |

Per-step compute at LA 0: audio encoder 9.9 ms, SA2F 4.6 ms, AVSM 2.1 ms, renderer 13.9 ms, other 1.2 ms.

For comparison, measured the same way: Ditto (online mode) has 480–840 ms of look-ahead, 982 ms latency and RTF
0.68; SadTalker is offline, with RTF 2.35. Their benchmark scripts are `baselines/ditto-talkinghead/benchmark.py` and
`baselines/SadTalker/benchmark.py`.

## CPU threads

Use a single PyTorch CPU thread (`torch.set_num_threads(1)`, the benchmark default). The per-step CPU work is small,
and PyTorch's default of one thread per core can stall the process for tens of milliseconds, particularly in
containers with a CPU limit.
