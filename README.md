# Multi-Constrained Randomized Smoothing Certificates (MCC)

**Jimin Cao, Aleksandar Bojchevski** · University of Cologne · NeurIPS 2026 ·
[Paper](https://openreview.net/forum?id=sAdaZuWvkE)

**Tighter certificates from mean *and* variance constraints across noise levels.**
Code of the paper; this repository implements Gaussian smoothing.

Randomized smoothing certifies any black-box model `f` through its smoothed version
`m(x) = E[f(x + z)]`, `z ~ N(0, σ²I)`. A certificate is a worst-case problem: *among all models
`h` that agree with the observed statistics, how low can `m(x + δ)` get for `‖δ‖₂ ≤ r`?*
More constraints leave fewer candidate models `h` and give a tighter certificate.

| Certificate | Constraints |
|---|---|
| NP (Cohen et al., 2019) | mean |
| VC (Schuchardt et al., 2023) | mean + variance |
| CDF (Kumar et al., 2020) | distribution of the output |
| DSRS (Li et al., 2022) | means at two noise levels |
| **MCC (ours)** | means + variances at two noise levels |

MCC reduces this problem over functions on `R^d` to an equivalent **two-dimensional** problem
(for spherical smoothing distributions) and computes provably valid bounds from a discretized SOCP
and its dual (Alg. 1). It gives tighter certificates at most radii for classification and regression,
at the same number of model evaluations. The experiments use two noise levels; the solver accepts any
number of them.

![Certified accuracy](assets/certified_accuracy.png)

*Certified accuracy at the same number of model evaluations: CIFAR-10 ResNet-110, CIFAR-10
diffusion classifier, ImageNet ResNet-50 (Fig. 2 of the paper).*

## Install

```bash
pip install -r requirements.txt
```

Tested with Python 3.10. The solver uses [MOSEK](https://www.mosek.com) if it is installed (free academic
license; used for the paper) and CLARABEL otherwise.

## Reproduce the paper

**Figures 2–8 and Table 2** from the stored results in `results/` (a few seconds):

```bash
python scripts/plot_figures.py --out figures
```

**Full pipeline**, here for the CIFAR-10 ResNet-110 (1,000 test images, 10,000 samples per file):

```bash
# 1. Monte Carlo samples (GPU): two noise levels, plus extra samples for NP / VC / CDF
python sampling/sample_resnet.py --dataset cifar10 --sigma 0.12 --seed 0 \
    --checkpoint models/cifar10/resnet110/noise_0.12/checkpoint.pth.tar \
    --out samples/cifar10_resnet110/sigma0.12.npy
#    same for sigma0.15.npy, extra_sigma0.12.npy, extra_sigma0.15.npy (a new --seed for every file)

# 2. All five certificates at radii 0, 0.01, ..., 1 (CPU)
python scripts/certify.py --dataset cifar10 --sigma1 0.12 --sigma2 0.15 --full-upper --workers 32 \
    --samples1 samples/cifar10_resnet110/sigma0.12.npy --extra1 samples/cifar10_resnet110/extra_sigma0.12.npy \
    --samples2 samples/cifar10_resnet110/sigma0.15.npy --extra2 samples/cifar10_resnet110/extra_sigma0.15.npy \
    --out results/cifar10_resnet110.npz

# 3. Figures
python scripts/plot_figures.py --out figures
```

Setting k certifies the model smoothed with `sigma<k>` (the reference noise level, σ₁ in the paper's
captions): on CIFAR-10, setting 1 has reference 0.12 and setting 2 reference 0.15.
Certification takes a median of 2–4 CPU minutes per image and setting. Our Monte Carlo samples
(about 90 GB) are not part of this repository; new samples give slightly different numbers.

<details>
<summary>Other models</summary>

**ImageNet ResNet-50** (σ = 0.25 / 0.30, every 50th validation image): as above with
`--dataset imagenet --data-dir /path/to/imagenet` and the checkpoint
`models/imagenet/resnet50/noise_0.25/checkpoint.pth.tar`.

**CIFAR-10 diffusion classifier** (σ = 0.12 / 0.15). The denoising step belongs to the base
classifier, so each setting needs its own samples of both noise levels:

```bash
D=samples/cifar10_diffusion
# setting 1: denoising step of sigma 0.12 (t = 573)
python sampling/sample_diffusion.py --sigma 0.12 --seed 0 --out $D/t573_sigma0.12.npy
python sampling/sample_diffusion.py --sigma 0.12 --seed 1 --out $D/t573_extra_sigma0.12.npy
python sampling/sample_diffusion.py --sigma 0.15 --timestep-sigma 0.12 --seed 2 --out $D/t573_sigma0.15.npy
# setting 2: denoising step of sigma 0.15 (t = 716)
python sampling/sample_diffusion.py --sigma 0.15 --seed 3 --out $D/t716_sigma0.15.npy
python sampling/sample_diffusion.py --sigma 0.15 --seed 4 --out $D/t716_extra_sigma0.15.npy
python sampling/sample_diffusion.py --sigma 0.12 --timestep-sigma 0.15 --seed 5 --out $D/t716_sigma0.12.npy

python scripts/certify.py --dataset cifar10 --sigma1 0.12 --sigma2 0.15 --full-upper --workers 32 \
    --samples1 $D/t573_sigma0.12.npy --extra1 $D/t573_extra_sigma0.12.npy --pair1 $D/t573_sigma0.15.npy \
    --samples2 $D/t716_sigma0.15.npy --extra2 $D/t716_extra_sigma0.15.npy --pair2 $D/t716_sigma0.12.npy \
    --out results/cifar10_diffusion.npz
```

**Udacity steering-angle regression** (ResNet-18 trained with σ = 0.25; DSRS / MCC use 2 × 25,000
samples, the other certificates 50,000):

```bash
python sampling/train_udacity.py --data-dir data/udacity --sigma 0.25 --out models/udacity_resnet18.pt
python sampling/sample_udacity.py --data-dir data/udacity --checkpoint models/udacity_resnet18.pt \
    --sigma 0.12 --seed 1 --out samples/udacity_resnet18/sigma0.12.npz      # and sigma 0.15, new --seed
python scripts/certify_regression.py --sigma1 0.12 --sigma2 0.15 --n-two-level 25000 \
    --samples1 samples/udacity_resnet18/sigma0.12.npz --samples2 samples/udacity_resnet18/sigma0.15.npz \
    --out results/regression_udacity_resnet18.npz
```

The stored regression results come from our original model (input dimension 57,600);
`train_udacity.py` is a cleaned re-implementation (input dimension 72,000), so its numbers differ
slightly.

**Runtime comparison with DSRS** (Sec. 4; paper: released DSRS code 77.4 s, without its SciPy overhead
1.6 s, ours 0.11 s per bound):

```bash
git clone https://github.com/llylly/DSRS
python scripts/runtime.py --dsrs DSRS     # needs torch, statsmodels; --light: DSRS without its SciPy overhead
```

</details>

## Repository

```
mcc/
  solver.py       two-dimensional reduction + certified conic solver (Alg. 1): certified_bound
  baselines.py    NP and VC in closed form
  confidence.py   confidence bounds on means, variances and the CDF
  certify.py      classification: samples -> bounds of all certificates
  regression.py   regression: samples -> bounds of all certificates
scripts/          certify.py, certify_regression.py, plot_figures.py, runtime.py
sampling/         Monte Carlo sampling of the base models (PyTorch)
results/          bounds behind all figures and tables of the paper
```

## Models and data

Model weights and data are not part of this repository. Sources:

- ResNet-110 / ResNet-50: checkpoints of [locuslab/smoothing](https://github.com/locuslab/smoothing), unpacked to `models/`.
- Diffusion classifier: `cifar10_uncond_50M_500K.pt` of
  [openai/improved-diffusion](https://github.com/openai/improved-diffusion) in `models/`; the ViT classifier
  `aaraki/vit-base-patch16-224-in21k-finetuned-cifar10` is downloaded from the Hugging Face hub.
- Udacity: [sample driving data](https://d17h27t6h515a5.cloudfront.net/topher/2016/December/584f6edd_data/data.zip),
  extracted to `data/udacity/`; the ResNet-18 is trained with `sampling/train_udacity.py`.

## License

MIT, see `LICENSE`. `sampling/improved_diffusion/` is taken from openai/improved-diffusion and
`sampling/archs/cifar_resnet.py` from [bearpaw/pytorch-classification](https://github.com/bearpaw/pytorch-classification)
(both MIT; their license files are next to the code).

## Citation

```bibtex
@inproceedings{cao2026mcc,
  title     = {Multi-Constrained Randomized Smoothing Certificates},
  author    = {Cao, Jimin and Bojchevski, Aleksandar},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=sAdaZuWvkE}
}
```
