# model.py
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0


class ForgeryClassifier(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.base_model = efficientnet_b0(pretrained=pretrained)
        n_features = self.base_model.classifier[1].in_features
        # Replace final layer with two classes (binary)
        self.base_model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(n_features, 2)
        )

    def forward(self, x):
        return self.base_model(x)
