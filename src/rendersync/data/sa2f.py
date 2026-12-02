"""SA2F training data: random 3 s audio segments with their tracked FLAME motion.

metadata.csv columns: audio_path, subject_id, split (train / val / test). Next to each audio.wav, driving.pt holds
flame_param [T, 412] (shape 300 | expression 100 | pose 6 | eyes 6) at 25 fps.
"""
import random

import librosa
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

SAMPLES_PER_FRAME = 640      # 16 kHz audio / 25 fps video


class SA2FDataset(Dataset):
    def __init__(self, audio_paths: list, segment_size: int = 48000, sample_rate: int = 16000):
        assert segment_size % SAMPLES_PER_FRAME == 0
        self.audio_paths = audio_paths
        self.segment_size = segment_size
        self.sample_rate = sample_rate
        self.frames_per_segment = segment_size // SAMPLES_PER_FRAME          # 75

    def __len__(self):
        return len(self.audio_paths)

    def __getitem__(self, idx):
        audio_path = self.audio_paths[idx]
        audio, _ = librosa.load(audio_path, sr=self.sample_rate)
        flame = torch.load(audio_path.replace("audio.wav", "driving.pt"), weights_only=False)["flame_param"]
        if not torch.isfinite(flame).all():     # failed tracking: remove the clip from metadata.csv
            raise ValueError(f"non-finite FLAME in {audio_path}")

        # short clips: repeat until one segment fits
        while flame.shape[0] < self.frames_per_segment or len(audio) < self.segment_size:
            audio = np.concatenate([audio, audio], axis=0)
            flame = torch.cat([flame, flame], dim=0)

        max_start = min(flame.shape[0] - self.frames_per_segment, (len(audio) - self.segment_size) // SAMPLES_PER_FRAME)
        start = random.randint(0, max_start)
        a0 = start * SAMPLES_PER_FRAME
        return {
            "audio": torch.from_numpy(audio[a0:a0 + self.segment_size].copy()).float(),     # [S]
            "flame": flame[start:start + self.frames_per_segment, 300:].clone().float(),    # [F, 112] motion only
        }


class SA2FDataModule(pl.LightningDataModule):
    def __init__(self, metadata_path: str, batch_size: int = 8, num_workers: int = 4, pin_memory: bool = True,
                 segment_size: int = 48000, sample_rate: int = 16000):
        super().__init__()
        self.save_hyperparameters(logger=False)     # the CLI logs the full config
        self.splits = None

    def setup(self, stage: str = None):
        if self.splits is None:
            df = pd.read_csv(self.hparams.metadata_path)
            self.splits = {
                split: SA2FDataset(df[df["split"] == split]["audio_path"].tolist(),
                                   segment_size=self.hparams.segment_size, sample_rate=self.hparams.sample_rate)
                for split in ("train", "val", "test")
            }

    def _loader(self, split: str):
        return DataLoader(self.splits[split], batch_size=self.hparams.batch_size, num_workers=self.hparams.num_workers,
                          pin_memory=self.hparams.pin_memory, shuffle=split == "train")

    def train_dataloader(self):
        return self._loader("train")

    def val_dataloader(self):
        return self._loader("val")

    def test_dataloader(self):
        return self._loader("test")
