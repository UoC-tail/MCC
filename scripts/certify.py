"""Compute all certificates (NP, VC, CDF, DSRS, MCC) of a classifier from two sample files.

    python scripts/certify.py --dataset cifar10 --sigma1 0.12 --sigma2 0.15 \
        --samples1 samples/cifar10_resnet110/sigma0.12.npy --extra1 samples/cifar10_resnet110/extra_sigma0.12.npy \
        --samples2 samples/cifar10_resnet110/sigma0.15.npy --extra2 samples/cifar10_resnet110/extra_sigma0.15.npy \
        --out results/cifar10_resnet110.npz

Output (.npz): bounds [images, radii, columns] (see `mcc.certify`), columns, radii, image_ids, labels,
pred1 / pred2 (top class under sigma1 / sigma2), config (json). Finished images are cached in <out>.parts/.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MCC_MOSEK_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per worker; parallelism comes from processes

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mcc.certify import ALPHA, N_SELECT, certify_image, result_columns  # noqa: E402

INPUT_DIM = {"cifar10": 3 * 32 * 32, "imagenet": 3 * 224 * 224}


def load_samples(path):
    """{image index: {"scores": [n, classes], "label": int}}, written by sampling/sample_*.py."""
    return np.load(path, allow_pickle=True).item()


def _work(e1, e2, x1, x2, p1, p2, s1, s2, radii, d, full_upper, part):
    bounds, pred1, pred2 = certify_image(e1, e2, s1, s2, radii, d, x1, x2, p1, p2, full_upper=full_upper)
    np.savez(part, bounds=bounds, pred1=pred1, pred2=pred2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=list(INPUT_DIM), required=True)
    p.add_argument("--samples1", required=True, help="samples under N(0, sigma1^2 I)")
    p.add_argument("--samples2", required=True, help="samples under N(0, sigma2^2 I)")
    p.add_argument("--sigma1", type=float, required=True)
    p.add_argument("--sigma2", type=float, required=True)
    p.add_argument("--extra1", help="extra samples under sigma1 for NP / VC / CDF")
    p.add_argument("--extra2", help="extra samples under sigma2 for NP / VC / CDF")
    p.add_argument("--pair1", help="samples under sigma2 for setting 1 (default: --samples2); for base classifiers "
                                   "that depend on the setting, e.g. the diffusion classifier")
    p.add_argument("--pair2", help="samples under sigma1 for setting 2 (default: --samples1)")
    p.add_argument("--out", required=True)
    p.add_argument("--r-max", type=float, default=1.0)
    p.add_argument("--r-step", type=float, default=0.01)
    p.add_argument("--images", type=int, nargs="*", help="subset of image indices (default: all)")
    p.add_argument("--full-upper", action="store_true",
                   help="also compute the upper bound over all other classes in full (columns *_up_full, Figs. 5-8)")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    radii = np.round(np.arange(0, args.r_max + args.r_step / 2, args.r_step), 10)
    d = INPUT_DIM[args.dataset]
    names = ("samples1", "samples2", "extra1", "extra2", "pair1", "pair2")
    files = {k: getattr(args, k) for k in names if getattr(args, k)}
    data = {k: load_samples(v) for k, v in files.items()}
    ids = args.images or sorted(data["samples1"])
    for k in files:  # every file must hold the same images
        for i in ids:
            if data[k][i]["label"] != data["samples1"][i]["label"]:
                raise ValueError(f"{files[k]} does not match {args.samples1} at image {i}")

    config = json.dumps(dict(dataset=args.dataset, sigma1=args.sigma1, sigma2=args.sigma2, alpha=ALPHA,
                             n_select=N_SELECT, full_upper=args.full_upper, **files))
    run = json.dumps(dict(config=config, radii=radii.tolist()))
    part_dir = args.out + ".parts"
    os.makedirs(part_dir, exist_ok=True)
    run_file = os.path.join(part_dir, "run.json")
    if os.path.exists(run_file) and open(run_file).read() != run:
        sys.exit(f"{part_dir} holds cached images of a different run; delete it or choose another --out")
    with open(run_file, "w") as f:
        f.write(run)
    part = {i: os.path.join(part_dir, f"{i}.npz") for i in ids}
    todo = [i for i in ids if not os.path.exists(part[i])]

    if todo:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            jobs = [pool.submit(_work, *(data[k][i] if k in data else None for k in names), args.sigma1, args.sigma2,
                                radii, d, args.full_upper, part[i]) for i in todo]
            for job in tqdm(as_completed(jobs), total=len(jobs), desc="images"):
                job.result()

    parts = [np.load(part[i]) for i in ids]
    np.savez_compressed(
        args.out,
        bounds=np.stack([f["bounds"] for f in parts]),
        columns=np.array(result_columns(args.full_upper)),
        radii=radii,
        image_ids=np.array(ids),
        labels=np.array([data["samples1"][i]["label"] for i in ids]),
        pred1=np.array([int(f["pred1"]) for f in parts]),
        pred2=np.array([int(f["pred2"]) for f in parts]),
        config=config,
    )
    print("saved", args.out)


if __name__ == "__main__":
    main()
