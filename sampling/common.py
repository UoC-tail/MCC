"""Monte Carlo sampling loop.

Sample file (.npy): dict {image index: entry}, one entry per image with
    scores   float16 [n_samples, classes]  softmax scores of the noisy copies
    mean, variance  float32 [classes]      their empirical mean / variance
    label    int
The file is saved after every image, so an interrupted run resumes.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def uniform_subset(n_total, n_images):
    """Every (n_total // n_images)-th test image."""
    return list(range(0, n_total, n_total // n_images))


@torch.no_grad()
def sample_scores(noisy_logits, x, n_samples, batch_size):
    """Softmax scores for n_samples noisy copies of x; `noisy_logits(batch)` adds the noise itself."""
    scores, s1, s2, total = [], 0.0, 0.0, 0
    while total < n_samples:
        bs = min(batch_size, n_samples - total)
        probs = F.softmax(noisy_logits(x.repeat((bs, 1, 1, 1))), dim=1).float()
        scores.append(probs.cpu().numpy().astype(np.float16))
        s1 = s1 + probs.sum(dim=0)
        s2 = s2 + (probs ** 2).sum(dim=0)
        total += bs
    mean = s1 / total
    var = torch.clamp(s2 / total - mean ** 2, min=0.0)
    return {
        "mean": mean.cpu().numpy().astype(np.float32),
        "variance": var.cpu().numpy().astype(np.float32),
        "scores": np.concatenate(scores, axis=0),
    }


def run_sampling(dataset, indices, noisy_logits, n_samples, batch_size, out_path, device="cuda"):
    """Sample all images in `indices` and save {index: entry} to out_path (.npy)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    results = np.load(out_path, allow_pickle=True).item() if os.path.exists(out_path) else {}
    for idx in tqdm([i for i in indices if i not in results], desc=os.path.basename(out_path)):
        x, label = dataset[idx]
        entry = sample_scores(noisy_logits, x.unsqueeze(0).to(device), n_samples, batch_size)
        entry["label"] = int(label)
        results[idx] = entry
        np.save(out_path, results)
        torch.cuda.empty_cache()
    return results
