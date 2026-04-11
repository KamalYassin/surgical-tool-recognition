
"""Baseline frame classifier models for laparoscopic tool recognition."""

from __future__ import annotations

from torch import Tensor, nn
from torchvision.models import ResNet50_Weights, resnet50

from surgical_tool_recognition.constants import NUM_CLASSES


class ResNet50ToolClassifier(nn.Module):
    """ResNet-50 baseline for multi-label laparoscopic tool classification.

    The model returns raw logits for each tool class. Sigmoid activation should
    be applied outside the model when probabilities are needed.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError(f"dropout must be in the range [0.0, 1.0), got {dropout}.")

        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = resnet50(weights=weights)
        in_features = self.backbone.fc.in_features

        if dropout > 0.0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
        else:
            self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, inputs: Tensor) -> Tensor:
        """Compute raw class logits for a batch of images.

        Args:
            inputs: Image tensor of shape ``[batch_size, 3, height, width]``.

        Returns:
            Logits tensor of shape ``[batch_size, num_classes]``.
        """

        return self.backbone(inputs)


def build_resnet50_tool_classifier(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.0,
) -> ResNet50ToolClassifier:
    """Build a ResNet-50 multi-label tool classifier."""

    return ResNet50ToolClassifier(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
    )
