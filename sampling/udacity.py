"""Udacity steering-angle regression: data split, frames and the ResNet-18 regressor.

Data: sample driving data of Udacity's behavioral-cloning project,
    https://d17h27t6h515a5.cloudfront.net/topher/2016/December/584f6edd_data/data.zip
extracted so that <data-dir>/driving_log.csv and <data-dir>/IMG/ exist. Steering angles lie in [-1, 1].
Split: all frames with a non-zero angle and 20% of the others, shuffled; the last 10% are the test set (454
frames), the 10% before the validation set.
Frames: cropped to rows 60:-25 (75 x 320) and scaled to [0, 1]. The noise is added to this crop, so the input
dimension of the certificate is 3 * 75 * 320 = 72,000.
"""
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

CROP = (60, 25)  # rows removed at the top and the bottom
INPUT_DIM = 3 * (160 - sum(CROP)) * 320  # 72,000
IMAGENET_MEAN_STD = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def splits(data_dir, seed=42, keep_zero=0.2, val=0.1, test=0.1):
    """(train, val, test) data frames of driving_log.csv."""
    df = pd.read_csv(os.path.join(data_dir, "driving_log.csv"), skipinitialspace=True)
    zero = df[df["steering"] == 0].sample(frac=keep_zero, random_state=seed)
    df = pd.concat([df[df["steering"] != 0], zero], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    n_test, n_val = int(len(df) * test), int(len(df) * val)
    n_train = len(df) - n_test - n_val
    return df.iloc[:n_train], df.iloc[n_train:n_train + n_val], df.iloc[n_train + n_val:]


def load_frame(data_dir, rel_path):
    """Cropped frame as uint8 tensor [3, 75, 320]."""
    img = np.asarray(Image.open(os.path.join(data_dir, rel_path.strip())).convert("RGB"))
    return torch.from_numpy(img[CROP[0]:img.shape[0] - CROP[1]].copy()).permute(2, 0, 1)


def load_frames(data_dir, df, cameras=("center",)):
    """Frames and angles; the side cameras get a steering correction of +-0.2 (plus up to 0.05, uniform)."""
    rng = np.random.default_rng(0)
    frames, angles = [], []
    for _, row in df.iterrows():
        for cam in cameras:
            shift = {"center": 0.0, "left": 0.2, "right": -0.2}[cam]
            jitter = 0.0 if cam == "center" else float(np.sign(shift)) * 0.05 * rng.random()
            frames.append(load_frame(data_dir, row[cam]))
            angles.append(float(np.clip(row["steering"] + shift + jitter, -1.0, 1.0)))
    return torch.stack(frames), torch.tensor(angles, dtype=torch.float32)


class Regressor(torch.nn.Module):
    """[0, 1] image batch [B, 3, 75, 320] -> steering angle [B]."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = torch.nn.Linear(self.net.fc.in_features, 1)
        mean, std = IMAGENET_MEAN_STD
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std).squeeze(1)


def add_noise(x, sigma, generator=None):
    """Add N(0, sigma^2 I) noise in [0, 1] pixel space; clipping to [0, 1] is part of the base model."""
    noise = torch.randn(x.shape, device=x.device, generator=generator)
    return (x + sigma * noise).clamp_(0.0, 1.0)
