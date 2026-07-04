"""ResNet-18 model loader."""

import torch
import torch.nn as nn
import torchvision


def load_resnet18(num_classes=10, pretrained=False, cifar=True):
    """Load a ResNet-18 model.

    Args:
        num_classes: Number of output classes (10 for CIFAR-10).
        pretrained: Load ImageNet-pretrained weights (only valid for the
            standard, non-CIFAR stem).
        cifar: Adapt the stem for small 32x32 inputs by replacing the 7x7
            stride-2 conv with a 3x3 stride-1 conv and removing the maxpool.
            Set False to keep the standard ImageNet architecture.

    Returns:
        A torch.nn.Module.
    """
    weights = "IMAGENET1K_V1" if pretrained else None
    model = torchvision.models.resnet18(weights=weights)

    if cifar:
        if pretrained:
            raise ValueError("pretrained=True is incompatible with cifar=True "
                             "(the modified stem has no pretrained weights).")
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()

    # Swap the final FC layer to match the target number of classes.
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


if __name__ == "__main__":
    model = load_resnet18(num_classes=10, cifar=True)
    x = torch.randn(2, 3, 32, 32)
    out = model(x)
    print(model.__class__.__name__)
    print(f"input: {tuple(x.shape)} -> output: {tuple(out.shape)}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params/1e6:.2f}M")
