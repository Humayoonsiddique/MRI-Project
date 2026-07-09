"""Run inference on a single MRI volume and save a slice overlay visualization."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.transforms import Compose, EnsureChannelFirstd, LoadImaged, NormalizeIntensityd, Orientationd

from src.model import build_unet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--case", type=str, required=True, help="Path to a NIfTI image file")
    p.add_argument("--in-channels", type=int, default=4)
    p.add_argument("--out-channels", type=int, default=3)
    p.add_argument("--patch-size", type=int, nargs=3, default=(96, 96, 96))
    p.add_argument("--out-png", type=str, default="prediction_overlay.png")
    return p.parse_args()


def run_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transforms = Compose([
        LoadImaged(keys="image"),
        EnsureChannelFirstd(keys="image"),
        Orientationd(keys="image", axcodes="RAS"),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ])
    data = transforms({"image": args.case})
    image = data["image"].unsqueeze(0).to(device)

    model = build_unet(in_channels=args.in_channels, out_channels=args.out_channels).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    with torch.no_grad():
        output = sliding_window_inference(image, tuple(args.patch_size), 4, model)
        pred = torch.argmax(output, dim=1)[0].cpu().numpy()

    mid_slice = pred.shape[-1] // 2
    base = image[0, 0].cpu().numpy()

    plt.figure(figsize=(6, 6))
    plt.imshow(base[:, :, mid_slice], cmap="gray")
    plt.imshow(pred[:, :, mid_slice], cmap="jet", alpha=0.4)
    plt.axis("off")
    plt.title("Predicted tumor segmentation overlay")
    plt.savefig(args.out_png, bbox_inches="tight", dpi=150)
    print(f"Saved overlay to {args.out_png}")


if __name__ == "__main__":
    run_inference(parse_args())
