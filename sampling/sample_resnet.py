"""Monte Carlo samples of the ResNets of Cohen et al. (2019), https://github.com/locuslab/smoothing.

CIFAR-10: ResNet-110 trained with noise 0.12 (models/cifar10/resnet110/noise_0.12/checkpoint.pth.tar)
ImageNet: ResNet-50 trained with noise 0.25 (models/imagenet/resnet50/noise_0.25/checkpoint.pth.tar)

    python sampling/sample_resnet.py --dataset cifar10 --sigma 0.12 --seed 0 \
        --checkpoint models/cifar10/resnet110/noise_0.12/checkpoint.pth.tar \
        --out samples/cifar10_resnet110/sigma0.12.npy
    python sampling/sample_resnet.py --dataset imagenet --sigma 0.25 --seed 0 --data-dir /path/to/imagenet \
        --checkpoint models/imagenet/resnet50/noise_0.25/checkpoint.pth.tar \
        --out samples/imagenet_resnet50/sigma0.25.npy
"""
import argparse
import os
import sys

import torch
from torchvision import datasets, transforms
from torchvision.models import resnet50

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archs.cifar_resnet import resnet as cifar_resnet  # noqa: E402
from common import run_sampling, uniform_subset  # noqa: E402

MEAN_STD = {
    "cifar10": ([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
    "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
}


class Normalize(torch.nn.Module):
    """Standardisation as the first layer, so that noise is added in [0, 1] pixel space."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def load_model(dataset, checkpoint):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    net = cifar_resnet(depth=110, num_classes=10) if dataset == "cifar10" else resnet50()
    # Checkpoints store Sequential(normalize, net); ImageNet nets were wrapped in DataParallel.
    state = {k.split(".", 1)[1].replace("module.", "", 1): v for k, v in ckpt["state_dict"].items()}
    net.load_state_dict(state)
    return torch.nn.Sequential(Normalize(*MEAN_STD[dataset]), net).cuda().eval()


def load_dataset(dataset, data_dir):
    if dataset == "cifar10":
        return datasets.CIFAR10(data_dir, train=False, download=True, transform=transforms.ToTensor())
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    return datasets.ImageFolder(os.path.join(data_dir, "val"), tf)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["cifar10", "imagenet"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sigma", type=float, required=True, help="std of the sampling noise")
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--n-images", type=int, default=1000)
    p.add_argument("--n-samples", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    model = load_model(args.dataset, args.checkpoint)
    data = load_dataset(args.dataset, args.data_dir)

    def noisy_logits(batch):
        return model(batch + torch.randn_like(batch) * args.sigma)

    run_sampling(data, uniform_subset(len(data), args.n_images), noisy_logits,
                 args.n_samples, args.batch_size, args.out)


if __name__ == "__main__":
    main()
