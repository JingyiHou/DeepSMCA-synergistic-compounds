# model_def.py
"""Standalone DeepSMCA model definition (no dependency on original project imports)."""

import torch
import torch.nn as nn
from torchvision.models import resnet18


class DeepSMCAModel(nn.Module):
    """Three-dimensional feature fusion model for anti-aging compound prediction.

    Architecture:
        D1 (208) -> Linear(512) -> sigmoid -> BN
        D2 (84)  -> Linear(512) -> ReLU    -> BN -> Dropout(0.1)
        D3 (2639*32 -> pool -> 2639) -> Linear(512) -> sigmoid -> BN
        Stack [3, 512] -> Linear(1024) -> reshape(3,32,32) -> Conv2d -> ResNet18 -> 2-class
    """

    def __init__(self):
        super().__init__()
        self.dense1 = nn.Linear(208, 512)
        self.dense2 = nn.Linear(84, 512)
        self.dense3 = nn.Linear(2639, 512)
        self.final_dense = nn.Linear(512, 1024)
        self.f_count = 3
        self.conv = nn.Conv2d(self.f_count, 3, 1)
        self.classifier = resnet18(num_classes=2)
        self.norm1 = nn.BatchNorm1d(512)
        self.norm2 = nn.BatchNorm1d(512)
        self.norm3 = nn.BatchNorm1d(512)
        self.dropout = nn.Dropout(0.1)
        self.relu = nn.ReLU()
        self.pool = nn.AvgPool1d(32)

    def forward(self, d1_feature, d2_feature, d3_feature):
        x1 = torch.sigmoid(self.dense1(d1_feature))
        x1 = self.norm1(x1)
        x2 = self.relu(self.dense2(d2_feature))
        x2 = self.norm2(x2)
        x2 = self.dropout(x2)
        x3 = torch.sigmoid(self.dense3(torch.flatten(self.pool(d3_feature), 1, -1)))
        x3 = self.norm3(x3)
        x = torch.stack([x1, x2, x3], dim=1)
        x = self.final_dense(x)
        x = x.view(-1, self.f_count, 32, 32)
        x = self.conv(x)
        x = self.classifier(x)
        return x

    def forward_concat(self, x_concat):
        """Forward pass from a single concatenated input vector.

        Used by SHAP explainer. Input shape: (batch, 208 + 84 + 2639).
        The D3 dimension is the pooled version (AvgPool1d(32) already applied
        in data preparation), so we skip the pool layer here.
        """
        d1 = x_concat[:, :208]
        d2 = x_concat[:, 208:292]
        d3 = x_concat[:, 292:]

        x1 = torch.sigmoid(self.dense1(d1))
        x1 = self.norm1(x1)
        x2 = self.relu(self.dense2(d2))
        x2 = self.norm2(x2)
        x2 = self.dropout(x2)
        x3 = torch.sigmoid(self.dense3(d3))
        x3 = self.norm3(x3)
        x = torch.stack([x1, x2, x3], dim=1)
        x = self.final_dense(x)
        x = x.view(-1, self.f_count, 32, 32)
        x = self.conv(x)
        x = self.classifier(x)
        return x


class DeepSynergyModel(nn.Module):
    """DeepSynergy-style DNN baseline for comparison.

    Simple feed-forward network on concatenated features.
    Ref: Preuer et al., Bioinformatics 2018.
    """

    def __init__(self, input_dim, hidden_dims=(512, 256, 128), num_classes=2, dropout=0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
