"""3D U-Net model definition, wrapping monai.networks.nets.UNet with the
channel/class configuration used for multi-modal brain MRI segmentation."""

from monai.networks.nets import UNet
from monai.networks.layers import Norm


def build_unet(in_channels=4, out_channels=3, channels=(16, 32, 64, 128, 256),
                strides=(2, 2, 2, 2), num_res_units=2):
    """
    Args:
        in_channels: number of input MRI modalities (e.g. 4 for FLAIR/T1/T1gd/T2)
        out_channels: number of output segmentation classes
            (e.g. background + tumor sub-regions)
        channels: feature channels at each U-Net resolution level
        strides: downsampling stride between levels
        num_res_units: residual units per level
    """
    return UNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=channels,
        strides=strides,
        num_res_units=num_res_units,
        norm=Norm.BATCH,
    )
