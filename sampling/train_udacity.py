"""Train the ResNet-18 steering-angle regressor with Gaussian noise augmentation (paper, Fig. 3).

    python sampling/train_udacity.py --data-dir data/udacity --sigma 0.25 --out models/udacity_resnet18.pt

Setup of Zargarbashi et al. (2025, App. E): ImageNet-pretrained ResNet-18, 200 epochs, Adam (lr 1e-4), batch
size 128, MSE loss, fresh noise for every batch. Training frames: center camera, its horizontal flip, and the
left / right cameras with a steering correction. The checkpoint with the lowest noisy validation MSE is kept.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from udacity import Regressor, add_noise, load_frames, splits  # noqa: E402


def evaluate(model, frames, angles, sigma, batch_size, generator):
    """(clean MSE, noisy MSE, clean MAE) on uint8 frames."""
    model.eval()
    clean, noisy = [], []
    with torch.no_grad():
        for i in range(0, len(frames), batch_size):
            x = frames[i:i + batch_size].float() / 255
            clean.append(model(x))
            noisy.append(model(add_noise(x, sigma, generator)))
    clean, noisy = torch.cat(clean), torch.cat(noisy)
    return (float(((clean - angles) ** 2).mean()), float(((noisy - angles) ** 2).mean()),
            float((clean - angles).abs().mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="folder with driving_log.csv and IMG/")
    p.add_argument("--sigma", type=float, default=0.25, help="noise std of the augmentation (pixels in [0, 1])")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train", type=int, help="use only the first N training rows (smoke test)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda")
    df_train, df_val, df_test = splits(args.data_dir, seed=args.seed)
    if args.max_train:
        df_train = df_train.iloc[:args.max_train]
    x_tr, y_tr = load_frames(args.data_dir, df_train, cameras=("center", "left", "right"))
    flip = (df_train["steering"].values != 0)
    x_c, y_c = load_frames(args.data_dir, df_train[flip])
    x_tr = torch.cat([x_tr, torch.flip(x_c, dims=[-1])]).to(dev)  # uint8 on the GPU
    y_tr = torch.cat([y_tr, -y_c]).to(dev)
    x_val, y_val = (t.to(dev) for t in load_frames(args.data_dir, df_val))
    x_te, y_te = (t.to(dev) for t in load_frames(args.data_dir, df_test))
    print(json.dumps({"train_frames": len(x_tr), "val": len(x_val), "test": len(x_te), **vars(args)}), flush=True)

    model = Regressor(pretrained=True).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    gen = torch.Generator(device=dev)
    best = float("inf")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(x_tr), device=dev)
        total = 0.0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            x = add_noise(x_tr[idx].float() / 255, args.sigma)
            loss = torch.nn.functional.mse_loss(model(x), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        gen.manual_seed(args.seed)  # same validation noise in every epoch
        val_clean, val_noisy, _ = evaluate(model, x_val, y_val, args.sigma, 512, gen)
        state = {"model": model.state_dict(), "epoch": epoch, "args": vars(args), "val_mse_noisy": val_noisy}
        torch.save(state, args.out + ".last")
        if val_noisy < best:
            best = val_noisy
            torch.save(state, args.out)
        print(json.dumps({"epoch": epoch, "train_mse_noisy": total / len(perm), "val_mse_clean": val_clean,
                          "val_mse_noisy": val_noisy, "best": best, "sec": round(time.time() - t0, 1)}), flush=True)

    model.load_state_dict(torch.load(args.out, map_location=dev, weights_only=True)["model"])
    gen.manual_seed(args.seed + 1)
    mse, mse_noisy, mae = evaluate(model, x_te, y_te, args.sigma, 512, gen)
    print(json.dumps({"test_best_checkpoint": torch.load(args.out, map_location="cpu", weights_only=True)["epoch"], "test_mse_clean": mse,
                      "test_mae_clean": mae, "test_mse_noisy": mse_noisy}), flush=True)


if __name__ == "__main__":
    main()
