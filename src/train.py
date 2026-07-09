"""Training loop for the 3D U-Net brain tumor segmentation model."""

import argparse
import os

import torch
from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete, Compose
from tqdm import tqdm

from src.data import get_dataloaders
from src.model import build_unet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--in-channels", type=int, default=4)
    p.add_argument("--out-channels", type=int, default=3)
    p.add_argument("--patch-size", type=int, nargs=3, default=(96, 96, 96))
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--val-interval", type=int, default=5)
    return p.parse_args()


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    train_loader, val_loader = get_dataloaders(
        args.data_dir, patch_size=tuple(args.patch_size), batch_size=args.batch_size
    )

    model = build_unet(in_channels=args.in_channels, out_channels=args.out_channels).to(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    dice_metric = DiceMetric(include_background=False, reduction="mean")

    post_pred = Compose([AsDiscrete(argmax=True, to_onehot=args.out_channels)])
    post_label = Compose([AsDiscrete(to_onehot=args.out_channels)])

    best_dice = -1.0

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for batch in pbar:
            inputs = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        print(f"Epoch {epoch + 1} mean loss: {epoch_loss / max(1, len(train_loader)):.4f}")

        if (epoch + 1) % args.val_interval == 0:
            model.eval()
            dice_metric.reset()
            with torch.no_grad():
                for val_batch in val_loader:
                    val_inputs = val_batch["image"].to(device)
                    val_labels = val_batch["label"].to(device)
                    val_outputs = sliding_window_inference(
                        val_inputs, tuple(args.patch_size), 4, model
                    )
                    val_outputs = [post_pred(i) for i in decollate_batch(val_outputs)]
                    val_labels_list = [post_label(i) for i in decollate_batch(val_labels)]
                    dice_metric(y_pred=val_outputs, y=val_labels_list)

            mean_dice = dice_metric.aggregate().item()
            print(f"Validation mean Dice: {mean_dice:.4f}")

            if mean_dice > best_dice:
                best_dice = mean_dice
                torch.save(model.state_dict(),
                           os.path.join(args.checkpoint_dir, "best_model.pth"))
                print(f"Saved new best model (Dice={best_dice:.4f})")

    print(f"Training complete. Best validation Dice: {best_dice:.4f}")


if __name__ == "__main__":
    train(parse_args())
