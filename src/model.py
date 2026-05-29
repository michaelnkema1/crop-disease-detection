"""
model.py — EfficientNet-B0 transfer learning model for crop disease detection.

Architecture:
    EfficientNet-B0 (pretrained ImageNet backbone)
    → Global Average Pooling  [built into timm]
    → Dropout(0.4)
    → Linear(1280 → 512) + BatchNorm1d + ReLU
    → Dropout(0.3)
    → Linear(512 → 29)   ← logits for 29 disease classes
"""

import torch
import torch.nn as nn
import timm

from config import MODEL_NAME, NUM_CLASSES, DROPOUT_RATE, BEST_MODEL_PATH


class CropDiseaseModel(nn.Module):
    """
    EfficientNet-B0 with a custom two-layer classifier head.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True):
        super().__init__()

        # Load backbone without its default classifier head
        self.backbone = timm.create_model(
            MODEL_NAME,
            pretrained=pretrained,
            num_classes=0,          # remove original head → outputs feature vector
            global_pool="avg",      # global average pooling after conv layers
        )

        # EfficientNet-B0 feature dimension after GAP = 1280
        in_features = self.backbone.num_features  # 1280

        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(p=DROPOUT_RATE),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes),
        )

        # Initialise head weights
        self._init_head()

    def _init_head(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)   # (B, 1280)
        logits   = self.classifier(features)  # (B, 29)
        return logits

    # ── Backbone freezing helpers ──────────────────────────────────────────────

    def freeze_backbone(self):
        """Phase 1: freeze all backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("[Model] Backbone frozen — training classifier head only.")

    def unfreeze_last_blocks(self, num_blocks: int = 2):
        """
        Phase 2: unfreeze the last `num_blocks` EfficientNet blocks + head.
        EfficientNet-B0 has blocks[0..6] + conv_head + bn2.
        """
        # First re-freeze everything
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Unfreeze conv_head + bn2 (the final feature extractor layers)
        for layer in [self.backbone.conv_head, self.backbone.bn2]:
            for param in layer.parameters():
                param.requires_grad = True

        # Unfreeze the last `num_blocks` MBConv blocks
        blocks = list(self.backbone.blocks)
        for block in blocks[-num_blocks:]:
            for param in block.parameters():
                param.requires_grad = True

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        print(f"[Model] Unfrozen last {num_blocks} blocks — "
              f"{trainable:,}/{total:,} params trainable.")

    def unfreeze_all(self):
        """Unfreeze every parameter."""
        for param in self.parameters():
            param.requires_grad = True
        print("[Model] All layers unfrozen.")

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str = BEST_MODEL_PATH):
        torch.save(self.state_dict(), path)
        print(f"[Model] Saved → {path}")

    @classmethod
    def load(cls, path: str = BEST_MODEL_PATH, num_classes: int = NUM_CLASSES) -> "CropDiseaseModel":
        model = cls(num_classes=num_classes, pretrained=False)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        print(f"[Model] Loaded ← {path}")
        return model


if __name__ == "__main__":
    model = CropDiseaseModel(pretrained=False)
    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy)
    print(f"Output shape: {out.shape}")   # Expected: (2, 29)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
