"""Certified lower / upper bounds for the steering-angle regressor (paper, Fig. 3).

    python scripts/certify_regression.py --sigma1 0.12 --sigma2 0.15 --n-two-level 25000 \
        --samples1 samples/udacity_resnet18/sigma0.12.npz --samples2 samples/udacity_resnet18/sigma0.15.npz \
        --out results/regression_udacity_resnet18.npz

Images: `random.Random(seed).sample(range(n_test), n_images)`. Outputs are (1 + angle) / 2, clipped to [0, 1].
Output (.npz): bounds [images, radii, columns] (see `mcc.regression`), columns, radii, image_ids, true_angle,
clean_prediction, config (json). Finished images are cached in <out>.parts/.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MCC_MOSEK_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per worker; parallelism comes from processes

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mcc.certify import result_columns  # noqa: E402
from mcc.regression import certify_regression_image  # noqa: E402


def _work(out1, out2, sigma1, sigma2, radii, d, n_two_level, part):
    np.savez(part, bounds=certify_regression_image(out1, out2, sigma1, sigma2, radii, d, n_two_level=n_two_level))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples1", required=True, help="outputs under N(0, sigma1^2 I), from sampling/sample_udacity.py")
    p.add_argument("--samples2", required=True)
    p.add_argument("--sigma1", type=float, required=True)
    p.add_argument("--sigma2", type=float, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-images", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-two-level", type=int, help="samples per noise level for DSRS / MCC (default: all)")
    p.add_argument("--input-dim", type=int, default=3 * 75 * 320, help="dimension of the noisy input")
    p.add_argument("--r-max", type=float, default=1.0)
    p.add_argument("--r-step", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    f1, f2 = np.load(args.samples1), np.load(args.samples2)
    out1, out2 = np.clip(f1["outputs"], 0, 1), np.clip(f2["outputs"], 0, 1)
    ids = sorted(random.Random(args.seed).sample(range(len(out1)), args.n_images))
    radii = np.round(np.arange(0, args.r_max + args.r_step / 2, args.r_step), 10)

    config = json.dumps({k: v for k, v in vars(args).items() if k not in ("out", "workers")})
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
            jobs = [pool.submit(_work, out1[i], out2[i], args.sigma1, args.sigma2, radii, args.input_dim,
                                args.n_two_level, part[i]) for i in todo]
            for job in tqdm(as_completed(jobs), total=len(jobs), desc="images"):
                job.result()

    np.savez_compressed(
        args.out,
        bounds=np.stack([np.load(part[i])["bounds"] for i in ids]),
        columns=np.array(result_columns()),
        radii=radii,
        image_ids=np.array(ids),
        true_angle=f1["true_angle"][ids],
        clean_prediction=f1["clean_prediction"][ids],
        config=config,
    )
    print("saved", args.out)


if __name__ == "__main__":
    main()
