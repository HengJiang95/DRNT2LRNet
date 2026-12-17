import argparse

import numpy as np
from scipy.io import loadmat
import torch

from utils import torch_psnr, torch_sam, torch_ssim


def main():
    parser = argparse.ArgumentParser(description="Evaluate an NHWC results MAT file.")
    parser.add_argument("results")
    args = parser.parse_args()
    data = loadmat(args.results)
    pred = torch.from_numpy(data["pred"]).float().permute(0, 3, 1, 2)
    truth = torch.from_numpy(data["truth"]).float().permute(0, 3, 1, 2)
    if pred.shape != truth.shape or not len(pred):
        parser.error("pred and truth must be nonempty NHWC arrays with the same shape.")
    for name, metric in (("PSNR", torch_psnr), ("SSIM", torch_ssim), ("SAM (rad)", torch_sam)):
        scores = [metric(p, t).item() for p, t in zip(pred, truth)]
        print(f"{name}: {np.mean(scores):.4f}", scores)


if __name__ == "__main__":
    main()
