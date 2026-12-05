"""Figures 2-8 and Table 2 of the paper from the result files in results/ (written by scripts/certify*.py).

    python scripts/plot_figures.py --out figures

Figures and table rows whose result file is missing are skipped.

Setting k uses sigma_k as the reference noise level (dashed: setting 1, solid: setting 2).
"""
import argparse
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tueplots import figsizes, fontsizes  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mcc.certify import ball_bounds, certified_correct  # noqa: E402

COLORS = {"MCC": "#59a14f", "DSRS": "#9c755f", "CDF": "#f28e2b", "VC": "#b07aa1", "NP": "#e15759"}
XMAX = {"cifar10_resnet110": 0.7, "cifar10_diffusion": 0.7, "imagenet_resnet50": 1.0}
BOUND_LABELS = ("Lower confidence", "Upper confidence", "Confidence gap")


def load(name):
    with np.load(os.path.join(ROOT, "results", name + ".npz")) as f:
        return {k: f[k] for k in f.files}


def column(res, name):
    return res["bounds"][:, :, list(res["columns"]).index(name)]


def certified_accuracy(res, method, k):
    """Fraction of images that are correctly classified and certified on the ball of radius r."""
    acc = certified_correct(res, method, k).mean(axis=0)
    acc[0] = (res["pred" + k] == res["labels"]).mean()  # r = 0: accuracy of the smoothed prediction
    return acc


def average_bounds(res, k):
    """Mean lower bound of the top class, mean upper bound over all other classes, and their gap."""
    lower = {m: column(res, f"{m}{k}").mean(axis=0) for m in COLORS}
    upper = {m: column(res, f"{m}{k}_up_full").mean(axis=0) for m in COLORS}
    return lower, upper, {m: np.clip(lower[m] - upper[m], 0, 1) for m in COLORS}


def new_figure():
    plt.rcParams.update(figsizes.icml2024_full())
    plt.rcParams.update(fontsizes.icml2024())
    return plt.subplots(1, 3)


def style(ax, ylabel, **kwargs):
    ax.set(xlabel="Perturbation radius $r$", ylabel=ylabel, **kwargs)
    ax.grid(True, alpha=0.3)


def shared_legend(fig, ax):
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=5, frameon=True,
               fontsize=8, columnspacing=1.0, handlelength=2.0, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))


def plot_both_settings(ax, r, curves):
    """curves[k][method] for the settings k = "1", "2"."""
    for m, color in COLORS.items():
        for k, ls in (("1", "--"), ("2", "-")):
            ax.plot(r, curves[k][m], label=m + k, color=color, linestyle=ls, linewidth=1)


def fig2():
    """Certified accuracy (CIFAR-10: setting 2, ImageNet: setting 1)."""
    fig, axes = new_figure()
    for ax, (name, k) in zip(axes, (("cifar10_resnet110", "2"), ("cifar10_diffusion", "2"), ("imagenet_resnet50", "1"))):
        res = load(name)
        for m, color in COLORS.items():
            ax.plot(res["radii"], certified_accuracy(res, m, k), label=m, linewidth=1, color=color)
        ax.legend()
        style(ax, "Certified accuracy", xlim=(0, XMAX[name]))
    fig.tight_layout()
    return fig


def fig3():
    """Regression: average bounds on the normalized steering angle on the ball of radius r (setting 2)."""
    res = load("regression_udacity_resnet18")
    sigma = json.loads(str(res["config"]))["sigma2"]
    fig, axes = new_figure()
    for m, color in COLORS.items():
        lower, upper = ball_bounds(column(res, m + "2"), column(res, m + "2_up"), res["radii"], sigma)
        lower, upper = lower.mean(axis=0), upper.mean(axis=0)
        for ax, curve in zip(axes, (lower, upper, upper - lower)):
            ax.plot(res["radii"], curve, label=m, linewidth=1, color=color)
    for ax, ylabel in zip(axes, ("Lower bound angle", "Upper bound angle", "Angle width")):
        ax.legend()
        style(ax, ylabel)
    fig.tight_layout()
    return fig


def fig4():
    """Certified accuracy, both settings."""
    fig, axes = new_figure()
    for ax, name in zip(axes, XMAX):
        res = load(name)
        curves = {k: {m: certified_accuracy(res, m, k) for m in COLORS} for k in "12"}
        plot_both_settings(ax, res["radii"], curves)
        top = max(c.max() for k in "12" for c in curves[k].values())
        style(ax, "Certified accuracy", xlim=(0, XMAX[name]), ylim=(-0.03, min(1.0, top + 0.06)))
    shared_legend(fig, axes[0])
    return fig


def fig_bounds(name):
    """Figs. 5-7: average bounds (setting 2)."""
    res = load(name)
    fig, axes = new_figure()
    for ax, curves, ylabel in zip(axes, average_bounds(res, "2"), BOUND_LABELS):
        for m, color in COLORS.items():
            ax.plot(res["radii"], curves[m], label=m, linewidth=1, color=color)
        ax.legend()
        style(ax, ylabel, xlim=(0, XMAX[name]))
    fig.tight_layout()
    return fig


def fig8():
    """Average bounds of the diffusion classifier, both settings."""
    res = load("cifar10_diffusion")
    bounds = {k: average_bounds(res, k) for k in "12"}
    fig, axes = new_figure()
    for i, (ax, ylabel) in enumerate(zip(axes, BOUND_LABELS)):
        plot_both_settings(ax, res["radii"], {k: bounds[k][i] for k in "12"})
        style(ax, ylabel, xlim=(0, 0.7))
    shared_legend(fig, axes[0])
    return fig


def table2():
    """Certified accuracy (%) at selected radii, settings 1 and 2."""
    for name, radii in (("cifar10_resnet110", (0.1, 0.2, 0.3, 0.4)), ("cifar10_diffusion", (0.1, 0.2, 0.3, 0.4)),
                        ("imagenet_resnet50", (0.2, 0.4, 0.6, 0.8))):
        try:
            res = load(name)
        except FileNotFoundError as e:
            print(f"\n{name}: skipped, missing {e.filename}")
            continue
        idx = np.searchsorted(res["radii"], np.array(radii) + 1e-9) - 1
        print(f"\n{name:20s}" + "".join(f"r={x:<6g}" for x in radii * 2))
        for m in COLORS:
            print(f"{m:20s}" + "".join(f"{100 * v:<8.1f}" for k in "12" for v in certified_accuracy(res, m, k)[idx]))


FIGURES = {
    "fig2_certified_accuracy": fig2,
    "fig3_regression": fig3,
    "fig4_certified_accuracy_both_settings": fig4,
    "fig5_bounds_cifar10_resnet110": lambda: fig_bounds("cifar10_resnet110"),
    "fig6_bounds_cifar10_diffusion": lambda: fig_bounds("cifar10_diffusion"),
    "fig7_bounds_imagenet_resnet50": lambda: fig_bounds("imagenet_resnet50"),
    "fig8_bounds_cifar10_diffusion_both_settings": fig8,
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.path.join(ROOT, "figures"))
    p.add_argument("--format", default="pdf", choices=["pdf", "png"])
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name, make in FIGURES.items():
        try:
            fig = make()
        except FileNotFoundError as e:
            plt.close("all")
            print(f"skipped {name}: missing {e.filename}")
            continue
        fig.savefig(os.path.join(args.out, f"{name}.{args.format}"), bbox_inches="tight", dpi=300)
        plt.close(fig)
        print("saved", name)
    print("\nTable 2: certified accuracy (%), setting 1 | setting 2")
    table2()


if __name__ == "__main__":
    main()
