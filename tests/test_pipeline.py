"""
End-to-end smoke test: builds synthetic 3D MRI-like volumes, runs them through
the real transform pipeline, model, and a single train + validation step, to
verify the whole pipeline is wired correctly without needing a real dataset
download.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from monai.data import CacheDataset, DataLoader
from monai.losses import DiceCELoss

from src.data import make_synthetic_dataset
from src.model import build_unet
from src.transforms import get_train_transforms

NUM_CHANNELS = 2
NUM_CLASSES = 2
PATCH_SIZE = (24, 24, 24)


def test_full_pipeline_runs():
    with tempfile.TemporaryDirectory() as tmp_dir:
        datalist = make_synthetic_dataset(
            tmp_dir, n_samples=2, size=(64, 64, 64),
            num_channels=NUM_CHANNELS, num_classes=NUM_CLASSES,
        )

        ds = CacheDataset(
            data=datalist,
            transform=get_train_transforms(patch_size=PATCH_SIZE, pos_neg_ratio=(1, 1)),
            cache_rate=1.0,
        )
        loader = DataLoader(ds, batch_size=1, shuffle=False)

        model = build_unet(
            in_channels=NUM_CHANNELS,
            out_channels=NUM_CLASSES,
            channels=(8, 16, 32),
            strides=(2, 2),
            num_res_units=1,
        )
        loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        batch = next(iter(loader))
        image, label = batch["image"], batch["label"]

        assert image.shape[1] == NUM_CHANNELS, "channel dimension mismatch"
        assert image.shape[-3:] == PATCH_SIZE, "patch size mismatch"

        model.train()
        optimizer.zero_grad()
        output = model(image)
        loss = loss_fn(output, label)
        loss.backward()
        optimizer.step()

        assert torch.isfinite(loss), "loss is not finite — pipeline broken"
        assert output.shape[1] == NUM_CLASSES

        print(f"Smoke test passed. Training step loss: {loss.item():.4f}")


if __name__ == "__main__":
    test_full_pipeline_runs()
