"""AVSM training data.

Clips are in <root>/videos/<subject>/<clip>/{audio.wav, driving.pt, GT.mp4}, reference avatars in
<root>/images/<subject>/<clip>.pt.

Each item is a 3 s audio segment with tracked FLAME and camera, plus a random 5-frame window with GT frames and mel
for the sync loss. right_margin_frames should equal the SA2F output delay, since the last frames of a segment have no
predicted motion.
"""
import os
import random

import cv2
import librosa
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from ..models.syncnet import SYNCNET_T, crop_syncnet_mel, syncnet_melspectrogram
from .reference import load_reference, reference_path_for

SAMPLES_PER_FRAME = 640      # 16 kHz / 25 fps


def read_frames(video_path: str, start: int, num: int) -> np.ndarray | None:
    """RGB uint8 [num, H, W, 3], or None if the video is too short."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(num):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames) if len(frames) == num else None


class AVSMDataset(Dataset):
    def __init__(self, audio_paths: list, segment_size: int = 48000, sample_rate: int = 16000,
                 min_left_context_frames: int = 10, right_margin_frames: int = 0, max_retries: int = 10):
        self.audio_paths = audio_paths
        self.sample_rate = sample_rate
        self.segment_size = segment_size
        self.frames_per_segment = segment_size // SAMPLES_PER_FRAME          # 75
        self.min_left_context = min_left_context_frames                     # audio before the sync window
        self.right_margin = right_margin_frames
        self.max_retries = max_retries

    def __len__(self):
        return len(self.audio_paths)

    def _load(self, idx):
        audio_path = self.audio_paths[idx]
        clip_dir = os.path.dirname(audio_path)
        audio, _ = librosa.load(audio_path, sr=self.sample_rate)
        driving = torch.load(os.path.join(clip_dir, "driving.pt"), weights_only=False)
        flame, transforms = driving["flame_param"].float(), driving["transforms"].float()
        if not (torch.isfinite(flame).all() and torch.isfinite(transforms).all()):   # failed tracking
            raise ValueError(f"non-finite FLAME/camera in {audio_path}; remove the clip from metadata.csv")
        n_valid = min(flame.shape[0], len(audio) // SAMPLES_PER_FRAME)
        if n_valid < SYNCNET_T:
            return None

        # mel of the whole clip, cropped below as in SyncNet training
        mel_full = syncnet_melspectrogram(audio)

        # short clips: zero-pad the audio and repeat the last frame
        Fs = self.frames_per_segment
        seg_start = random.randint(0, max(0, n_valid - Fs))
        seg_valid = min(Fs, n_valid - seg_start)

        # sync window [s, s + 5)
        hi = seg_valid - SYNCNET_T - self.right_margin
        if hi < 0:
            return None
        s_rel = random.randint(min(self.min_left_context, hi), hi)
        s_abs = seg_start + s_rel
        mel = crop_syncnet_mel(mel_full, s_abs)
        frames = read_frames(os.path.join(clip_dir, "GT.mp4"), s_abs, SYNCNET_T)
        if mel is None or frames is None:
            return None

        a0 = seg_start * SAMPLES_PER_FRAME
        seg_audio = np.zeros(self.segment_size, dtype=np.float32)
        chunk = audio[a0:a0 + self.segment_size]
        seg_audio[:len(chunk)] = chunk

        f_idx = torch.arange(seg_start, seg_start + Fs).clamp(max=n_valid - 1)
        f_image, f_planes, ref_flame = load_reference(reference_path_for(audio_path))
        return {
            "audio": torch.from_numpy(seg_audio),                                       # [S]
            "gt_transform": transforms[f_idx],                                          # [F, 3, 4] camera
            "sync_start": torch.tensor(s_rel, dtype=torch.long),                        # relative to the segment
            "mel": torch.from_numpy(mel).float().unsqueeze(0),                          # [1, 80, 16]
            "gt_frames": torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0,  # [5, 3, H, W]
            "f_image": f_image,                                                         # [3, 518, 518]
            "plane_points": f_planes["plane_points"],                                   # [P, 3]
            "plane_dirs": f_planes["plane_dirs"],                                       # [3]
            "shape": ref_flame[:300].float(),       
        }

    def __getitem__(self, idx):
        for _ in range(self.max_retries):
            try:
                item = self._load(idx)
            except Exception as e:      # bad files
                print(f"[AVSMDataset] failed on {self.audio_paths[idx]}: {e}")
                item = None
            if item is not None:
                return item
            idx = random.randint(0, len(self.audio_paths) - 1)
        raise RuntimeError("AVSMDataset: too many consecutive invalid samples")


class AVSMDataModule(pl.LightningDataModule):
    def __init__(self, metadata_path: str, batch_size: int = 2, num_workers: int = 4, pin_memory: bool = True,
                 segment_size: int = 48000, sample_rate: int = 16000, min_left_context_frames: int = 10,
                 right_margin_frames: int = 0):
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.splits = None

    def _paths(self, df, split):
        paths = df[df["split"] == split]["audio_path"].tolist()
        kept = [p for p in paths if os.path.exists(reference_path_for(p))]
        if len(kept) < len(paths):
            print(f"[AVSMDataModule] {split}: dropped {len(paths) - len(kept)}/{len(paths)} clips without a reference image")
        return kept

    def setup(self, stage: str = None):
        if self.splits is None:
            df = pd.read_csv(self.hparams.metadata_path)
            h = self.hparams
            self.splits = {
                split: AVSMDataset(self._paths(df, split), segment_size=h.segment_size, sample_rate=h.sample_rate,
                                   min_left_context_frames=h.min_left_context_frames,
                                   right_margin_frames=h.right_margin_frames)
                for split in ("train", "val", "test")
            }

    def _loader(self, split: str):
        train = split == "train"
        return DataLoader(self.splits[split], batch_size=self.hparams.batch_size, num_workers=self.hparams.num_workers,
                          pin_memory=self.hparams.pin_memory, shuffle=train, drop_last=train)

    def train_dataloader(self):
        return self._loader("train")

    def val_dataloader(self):
        return self._loader("val")

    def test_dataloader(self):
        return self._loader("test")
