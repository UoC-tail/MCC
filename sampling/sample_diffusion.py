"""Monte Carlo samples of the diffusion denoised smoothed classifier of Carlini et al. (2023) on CIFAR-10.

Gaussian noise -> one-step denoising with an unconditional diffusion model -> ViT-B/16 classifier.
    diffusion  : cifar10_uncond_50M_500K.pt from https://github.com/openai/improved-diffusion
    classifier : "aaraki/vit-base-patch16-224-in21k-finetuned-cifar10" (Hugging Face hub)

The denoising step is part of the base classifier, so both noise levels of a setting use the step of the
setting's reference noise level (--timestep-sigma; t = 573 for 0.12, t = 716 for 0.15):
    python sampling/sample_diffusion.py --sigma 0.12 --seed 0 --out samples/cifar10_diffusion/t573_sigma0.12.npy
    python sampling/sample_diffusion.py --sigma 0.15 --timestep-sigma 0.12 --seed 1 \
        --out samples/cifar10_diffusion/t573_sigma0.15.npy
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from transformers import AutoModelForImageClassification

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_sampling, uniform_subset  # noqa: E402
from improved_diffusion.script_util import (  # noqa: E402
    args_to_dict, create_model_and_diffusion, model_and_diffusion_defaults)

# Hyper-parameters of cifar10_uncond_50M_500K.pt (L_hybrid, cosine schedule).
DIFFUSION_ARGS = dict(
    image_size=32, num_channels=128, num_res_blocks=3, num_heads=4, num_heads_upsample=-1,
    attention_resolutions="16,8", dropout=0.3, learn_sigma=True, sigma_small=False, class_cond=False,
    diffusion_steps=4000, noise_schedule="cosine", timestep_respacing="", use_kl=False,
    predict_xstart=False, rescale_timesteps=True, rescale_learned_sigmas=True, use_checkpoint=False,
    use_scale_shift_norm=True,
)
CLASSIFIER = "aaraki/vit-base-patch16-224-in21k-finetuned-cifar10"


class DiffusionRobustModel(torch.nn.Module):
    def __init__(self, diffusion_ckpt):
        super().__init__()
        defaults = model_and_diffusion_defaults()
        self.unet, self.diffusion = create_model_and_diffusion(
            **args_to_dict(type("A", (), DIFFUSION_ARGS), defaults.keys()))
        self.unet.load_state_dict(torch.load(diffusion_ckpt, map_location="cpu"))
        self.unet.eval().cuda()
        self.classifier = AutoModelForImageClassification.from_pretrained(CLASSIFIER).eval().cuda()

    def timestep(self, sigma):
        """Smallest t whose noise level sqrt(1 - a_t) / sqrt(a_t) reaches 2 sigma ([-1, 1] scale)."""
        t, level = 0, 0.0
        while level < 2 * sigma:
            t += 1
            level = self.diffusion.sqrt_one_minus_alphas_cumprod[t] / self.diffusion.sqrt_alphas_cumprod[t]
        return t

    @torch.no_grad()
    def forward(self, x, t, sigma):
        """x in [0, 1]: add N(0, sigma^2 I) noise, denoise in one step at step t and classify."""
        x = x * 2 - 1
        t_batch = torch.full((len(x),), t, device=x.device, dtype=torch.long)
        x_t = float(self.diffusion.sqrt_alphas_cumprod[t]) * (x + 2 * sigma * torch.randn_like(x))
        x0 = self.diffusion.p_sample(self.unet, x_t, t_batch, clip_denoised=True)["pred_xstart"]
        x0 = F.interpolate(x0, (224, 224), mode="bicubic", antialias=True)
        return self.classifier(x0).logits


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sigma", type=float, required=True, help="std of the sampling noise (pixels in [0, 1])")
    p.add_argument("--out", required=True)
    p.add_argument("--diffusion-ckpt", default="models/cifar10_uncond_50M_500K.pt")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--n-images", type=int, default=1000)
    p.add_argument("--n-samples", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=1_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timestep-sigma", type=float, help="noise level of the denoising step (default: --sigma)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    model = DiffusionRobustModel(args.diffusion_ckpt)
    t = model.timestep(args.sigma if args.timestep_sigma is None else args.timestep_sigma)
    print(f"denoising step t = {t}", flush=True)
    data = datasets.CIFAR10(args.data_dir, train=False, download=True, transform=transforms.ToTensor())
    run_sampling(data, uniform_subset(len(data), args.n_images), lambda b: model(b, t, args.sigma),
                 args.n_samples, args.batch_size, args.out)


if __name__ == "__main__":
    main()
