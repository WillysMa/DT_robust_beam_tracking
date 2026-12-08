"""Paired real / DT image sequences with beam labels.

Each CSV row describes one sequence. Columns used:
  camera1..camera8          image paths of the 8 observation slots (t-7, ..., t)
  beam1..beam8              beam-power files of these slots (beam8 = current slot t)
  future_beam1..future_beamJ  beam-power files of the future slots t+1, ..., t+J
Paths are relative to the dataset root. Row i of the real CSV and row i of the
DT CSV must describe the same sequence. Beam labels always come from the real data.
"""

import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def load_beam_powers(path):
    """Received power of every codebook beam. Accepts one column (power) or
    two columns (beam index, power)."""
    p = np.loadtxt(path, dtype=np.float64)
    p = p[:, -1] if p.ndim == 2 else p.ravel()
    ok = np.isfinite(p)
    if not ok.any():
        return np.zeros_like(p)
    if not ok.all():  # fill invalid entries from neighboring beams
        idx = np.arange(p.size)
        p = np.interp(idx, idx[ok], p[ok])
    return np.maximum(p, 0.0)


def soft_label(powers, temperature):
    """Beam-power-based smoothed target: softmax(log(power) / temperature)."""
    if powers.sum() <= 0:
        return np.full(powers.shape, 1.0 / powers.size, dtype=np.float32)
    logits = np.log(powers + 1e-12) / temperature
    probs = np.exp(logits - logits.max())
    return (probs / probs.sum()).astype(np.float32)


class RealDTDataset(Dataset):
    def __init__(self, real_root, real_csv, dt_root, dt_csv, seq_len=8, num_future=3, temperature=2.0):
        self.real_root, self.dt_root = real_root, dt_root
        self.real = pd.read_csv(os.path.join(real_root, real_csv))
        self.dt = pd.read_csv(os.path.join(dt_root, dt_csv))
        if len(self.real) != len(self.dt):
            raise ValueError(f"Real ({len(self.real)}) and DT ({len(self.dt)}) CSVs must have the same rows.")
        self.cams = [f"camera{i}" for i in range(1, seq_len + 1)]
        # Label files for horizons t, t+1, ..., t+J.
        self.label_cols = [f"beam{seq_len}"] + [f"future_beam{j}" for j in range(1, num_future + 1)]
        self.temperature = temperature
        self.transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])

    def __len__(self):
        return len(self.real)

    def _images(self, root, row):
        frames = []
        for c in self.cams:
            x = self.transform(Image.open(os.path.join(root, str(row[c]).lstrip("/"))).convert("RGB"))
            frames.append((x - x.mean()) / (x.std(unbiased=False) + 1e-6))  # per-image normalization
        return torch.stack(frames)  # [T, 3, 224, 224]

    def __getitem__(self, idx):
        real_row, dt_row = self.real.iloc[idx], self.dt.iloc[idx]
        powers = [load_beam_powers(os.path.join(self.real_root, str(real_row[c]).lstrip("/")))
                  for c in self.label_cols]
        hard = torch.tensor([int(np.argmax(p)) for p in powers], dtype=torch.long)          # [J+1]
        soft = torch.from_numpy(np.stack([soft_label(p, self.temperature) for p in powers]))  # [J+1, C]
        return self._images(self.real_root, real_row), self._images(self.dt_root, dt_row), hard, soft
