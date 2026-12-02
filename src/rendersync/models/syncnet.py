"""Frozen lip-sync expert (Wav2Lip-style SyncNet trained on LRS2): the sync critic S(V, A) for AVSM training.

It reproduces SyncNet's training input pipeline:
  faces: S3FD face box -> resize 96x96 -> lower half (48x96) -> BGR -> 5 frames stacked on channels -> [B, 15, 48, 96]
  audio: Wav2Lip mel spectrogram (80 bins, 80 frames/s) -> 16 mel frames (0.2 s) from int(80 * frame / 25) -> [B, 1, 80, 16]
The face crop is differentiable w.r.t. the rendered pixels; only the box detection is not.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from third_party.syncnet.audio import melspectrogram
from third_party.syncnet.face_detection import BoxDetector
from third_party.syncnet.syncnet import SyncNet_color

SYNCNET_T = 5               # video frames per sync window (200 ms)
SYNCNET_MEL_STEP = 16       # mel frames per sync window (200 ms)
SYNCNET_IMG_SIZE = 96
MEL_FPS = 80.0              # 16000 / hop 200
VIDEO_FPS = 25.0


def syncnet_melspectrogram(wav: np.ndarray) -> np.ndarray:
    """wav: float32 mono 16 kHz -> [N_mel_frames, 80] (as in SyncNet's dataset)."""
    return melspectrogram(wav).T


def crop_syncnet_mel(mel: np.ndarray, frame_idx: int) -> np.ndarray | None:
    """mel [N, 80] of the whole clip -> [80, 16] for the window starting at video frame `frame_idx` of the clip,
    or None if it runs past the end."""
    start = int(MEL_FPS * (frame_idx / VIDEO_FPS))
    out = mel[start:start + SYNCNET_MEL_STEP]
    return out.T if out.shape[0] == SYNCNET_MEL_STEP else None


def load_syncnet(ckpt_path: str) -> nn.Module:
    model = SyncNet_color()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:      # Lightning checkpoint
        sd = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt:         # Wav2Lip-style checkpoint
        sd = ckpt["model"]
    else:
        sd = ckpt
    model.load_state_dict({k.removeprefix("module.").removeprefix("model."): v for k, v in sd.items()})
    return model


class SyncNetExpert(nn.Module):
    """Frozen SyncNet + S3FD box detector. forward(frames, mel) -> sync score [B] in [0, 1], valid [B]."""

    def __init__(self, ckpt_path: str, s3fd_path: str, detector_batch_size: int = 32):
        super().__init__()
        self.syncnet = load_syncnet(ckpt_path).eval().requires_grad_(False)
        self.s3fd_path = s3fd_path
        self.detector_batch_size = detector_batch_size
        self._detector = None        # built on first use, on the frames' device

    def train(self, mode: bool = True):
        return super().train(False)    # always frozen

    @torch.no_grad()
    def detect_boxes(self, frames: torch.Tensor) -> list:
        """frames [N, 3, H, W] RGB in [0, 1] -> list of (x1, y1, x2, y2) or None."""
        if self._detector is None:
            device = frames.device
            self._detector = BoxDetector(self.s3fd_path, f"cuda:{device.index or 0}" if device.type == "cuda" else "cpu")
        imgs = (frames.detach().clamp(0, 1) * 255.0).flip(1).permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)  # BGR
        boxes = []
        for i in range(0, len(imgs), self.detector_batch_size):
            boxes.extend(self._detector.detect(imgs[i:i + self.detector_batch_size]))
        return boxes

    def crop_faces(self, frames: torch.Tensor):
        """frames [B, 5, 3, H, W] RGB in [0, 1] -> faces [B, 15, 48, 96] in SyncNet's layout, valid [B].
        A frame without a detection reuses the median box of its window; a window without any is invalid."""
        B, T, C, H, W = frames.shape
        boxes = self.detect_boxes(frames.reshape(B * T, C, H, W))
        faces, valid = [], []
        for b in range(B):
            win = boxes[b * T:(b + 1) * T]
            found = [bx for bx in win if bx is not None and bx[2] > bx[0] and bx[3] > bx[1]]
            if not found:
                valid.append(False)
                faces.append(frames.new_zeros(T * 3, SYNCNET_IMG_SIZE // 2, SYNCNET_IMG_SIZE))
                continue
            fallback = tuple(int(v) for v in np.median(np.array(found), axis=0))
            crops = []
            for t in range(T):
                x1, y1, x2, y2 = win[t] if (win[t] is not None and win[t] in found) else fallback
                x2, y2 = min(x2, W), min(y2, H)
                crop = frames[b, t, :, y1:y2, x1:x2].unsqueeze(0)
                crop = F.interpolate(crop, size=(SYNCNET_IMG_SIZE, SYNCNET_IMG_SIZE), mode="bilinear", align_corners=False)
                crops.append(crop[0, :, SYNCNET_IMG_SIZE // 2:].flip(0))   # lower half, RGB -> BGR
            faces.append(torch.cat(crops, dim=0))
            valid.append(True)
        return torch.stack(faces, dim=0), torch.tensor(valid, device=frames.device)

    def forward(self, frames: torch.Tensor, mel: torch.Tensor):
        """frames [B, 5, 3, H, W] RGB in [0, 1]; mel [B, 1, 80, 16] -> cosine sync score [B], valid [B]."""
        faces, valid = self.crop_faces(frames)
        a, v = self.syncnet(mel, faces)
        return (a * v).sum(dim=-1), valid      # both embeddings L2-normalised
