import torch
import torch.nn as nn
import torchvision.models as models


def get_model(num_classes=2, unfreeze_last_n_layers=1):
    """
    ResNet18 with optional partial unfreezing for better fine-tuning.

    Args:
        num_classes: number of output classes (2 for Normal/Pneumonia)
        unfreeze_last_n_layers: how many of the final ResNet blocks to unfreeze.
                                0 = freeze all (original behaviour)
                                1 = unfreeze layer4 (recommended)
                                2 = unfreeze layer3 + layer4
    """
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Freeze everything first
    for param in model.parameters():
        param.requires_grad = False

    # Selectively unfreeze the last N "layer" blocks
    # ResNet18 blocks: layer1, layer2, layer3, layer4
    blocks = [model.layer1, model.layer2, model.layer3, model.layer4]
    for block in blocks[-unfreeze_last_n_layers:]:
        for param in block.parameters():
            param.requires_grad = True

    # Replace the classifier head (always trainable)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes)
    )

    return model


def count_trainable_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params:     {total:,}")
    print(f"Trainable params: {trainable:,}  ({100*trainable/total:.1f}%)")
