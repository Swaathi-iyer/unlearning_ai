"""The single shared U-Net used by every experiment in this project."""
import segmentation_models_pytorch as smp


def build_unet(classes=1, encoder_weights="imagenet"):
    """ResNet-34 U-Net. encoder_weights=None gives the from-scratch-encoder ablation."""
    return smp.Unet("resnet34", encoder_weights=encoder_weights, classes=classes)
