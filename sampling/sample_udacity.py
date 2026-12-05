"""Monte Carlo samples of the ResNet-18 steering-angle regressor (paper, Fig. 3).

    python sampling/sample_udacity.py --data-dir data/udacity --checkpoint models/udacity_resnet18.pt \
        --sigma 0.12 --seed 1 --out samples/udacity_resnet18/sigma0.12.npz

Sample file (.npz): outputs float32 [test frames, n_samples] = (1 + angle) / 2 for noisy copies of each test
frame, true_angle and clean_prediction (same mapping).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from udacity import Regressor, add_noise, load_frames, splits  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sigma", type=float, required=True, help="std of the sampling noise (pixels in [0, 1])")
    p.add_argument("--n-samples", type=int, default=50_000)
    p.add_argument("--batch-size", type=int, default=5_000)
    p.add_argument("--max-images", type=int, help="only the first N test frames (smoke test)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    dev = torch.device("cuda")
    ckpt = torch.load(args.checkpoint, map_location=dev, weights_only=True)
    model = Regressor(pretrained=False).to(dev).eval()
    model.load_state_dict(ckpt["model"])
    _, _, df_test = splits(args.data_dir, seed=ckpt["args"]["seed"])
    frames, angles = load_frames(args.data_dir, df_test)
    if args.max_images:
        frames, angles = frames[:args.max_images], angles[:args.max_images]
    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed)
    outputs = np.empty((len(frames), args.n_samples), dtype=np.float32)
    clean = np.empty(len(frames))
    t0 = time.time()
    with torch.no_grad():
        for i, frame in enumerate(frames):
            x = frame.to(dev).float().unsqueeze(0) / 255
            clean[i] = float(model(x))
            for j in range(0, args.n_samples, args.batch_size):
                b = min(args.batch_size, args.n_samples - j)
                outputs[i, j:j + b] = ((1 + model(add_noise(x.expand(b, -1, -1, -1), args.sigma, gen))) / 2).cpu().numpy()
            if i % 50 == 0 or i == len(frames) - 1:
                print(f"{i + 1}/{len(frames)} frames, {time.time() - t0:.0f} s", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, outputs=outputs, true_angle=(1 + angles.numpy().astype(np.float64)) / 2,
             clean_prediction=(1 + clean) / 2,
             source=f"sampling/sample_udacity.py sigma={args.sigma} seed={args.seed} checkpoint={args.checkpoint}")
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
