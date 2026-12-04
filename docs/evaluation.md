# Evaluation

Methods are compared on held-out clips with image metrics (PSNR, SSIM, LPIPS) against the ground-truth video, and
lip-sync metrics (LSE-C, LSE-D). Evaluation has two steps: generate one video per clip for each method, then score
all videos with the same scripts.

<!-- TODO: describe the test set (source, number of clips / identities) and how to obtain it -->
```
evaluations/data/
├── metadata.csv               video_id, audio_path, image_path, GT_video_path, driving_path
├── GT/
│   ├── audios/<id>.wav        driving speech (16 kHz)
│   ├── images/<id>.{png,pt}   reference frame and its tracked avatar
│   ├── videos/<id>.mp4        ground-truth video with audio
│   └── driving_params/<id>.pt tracked FLAME parameters and camera
└── <method>/
    ├── <id>.mp4               generated videos, same file names as GT/videos
    └── metrics.json           settings and generation time per clip (optional)
```

## 1. Generate

For RenderSync:

```bash
python scripts/evaluation.py --sa2f checkpoints/sa2f_la0.ckpt                                   # -> evaluations/data/sa2f_la0/
python scripts/evaluation.py --sa2f checkpoints/sa2f_la0.ckpt --avsm checkpoints/avsm_la0.ckpt  # -> evaluations/data/sa2f_la0+avsm_la0/
python scripts/evaluation.py ... --camera gt --gt_eyes                                          # "+GT pose" -> ..._gtcam_gteyes/
```

Motion is computed in streaming mode (`--offline` processes the whole clip at once, with the same result). By default
videos are rendered from a frontal camera, with head rotation predicted by the model, since the baselines receive no
ground-truth pose. `--camera gt` renders with the tracked ground-truth camera (head pose) and `--gt_eyes` takes the eye
pose from the tracking; together they give the "+GT pose" setting. Clips whose video already exists are skipped.

Baselines are generated with their official implementations into `evaluations/data/<method>/` using the same clip
file names: [Ditto](https://github.com/antgroup/ditto-talkinghead) in its online (streaming) mode, and
[SadTalker](https://github.com/OpenTalker/SadTalker) with `--still --preprocess full --size 512`.

## 2. Score

```bash
python evaluations/evaluate_overall.py                             # whole frame + lip sync, every method in evaluations/data/
python evaluations/evaluate_mouth.py                               # mouth region, aligned per frame
python evaluations/evaluate_overall.py --methods ditto sadtalker   # selected methods (same option for both scripts)
python evaluations/evaluate_overall.py --summary_only              # rebuild the summary from saved scores
```

| Metric | Script | Definition |
|---|---|---|
| PSNR ↑, SSIM ↑, LPIPS ↓ | overall | Full frame. Generated frames are resized to the ground-truth resolution, and frame *i* is compared with ground-truth frame *i* up to the shorter video. Averaged per clip, then over clips. SSIM follows scikit-image (7×7 uniform window); LPIPS uses AlexNet. |
| LSE-C ↑, LSE-D ↓ | overall | Lip-sync confidence and distance ([Wav2Lip](https://github.com/Rudrabha/Wav2Lip) protocol) using `syncnet_v2.model` from syncnet_python: S3FD face crops, MFCC features of the 16 kHz audio, and an offset search over ±15 frames. All methods are scored against the ground-truth audio, and the ground-truth videos are scored as a reference. |
| Mouth PSNR ↑, SSIM ↑, LPIPS ↓ | mouth | The same metrics on 128×128 mouth crops that are aligned per frame (see below). |

The evaluation SyncNet is independent of the expert used to train AVSM, so the lip-sync scores do not reward
overfitting to the training critic.

**Mouth alignment.** Methods differ in head pose: 2D baselines generate their own head motion. To compare mouths
rather than poses, `evaluate_mouth.py` detects 68 facial landmarks
([face-alignment](https://github.com/1adrianb/face-alignment)) on every frame of every video, including the ground
truth. Each frame is mapped onto the clip's median ground-truth shape with a similarity transform (scale, rotation,
translation) fitted to the eye and nose landmarks only, so the mouth opening is not normalised away. All videos are
then cropped with the same box around the reference mouth. This removes differences in position, scale and in-plane
rotation for every method alike; out-of-plane head rotation cannot be undone by a 2D transform. Use `--save_crops`
to write side-by-side videos of the ground-truth and generated crops.

## Results files

Scores are written to `evaluations/results/overall/` and `evaluations/results/mouth/`: one file per method
(`<method>.csv`, one row per clip; `gt.csv` holds the ground-truth lip-sync reference) and `summary.csv` with the mean
per method; the overall summary also lists RTF and FPS from `metrics.json`. Clips that already have a score are
skipped, so an interrupted run can be resumed and new methods can be added incrementally; delete a method's CSV to
re-score it.
