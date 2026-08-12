"""Combination-effect network used for the synergy-score comparison.

`single_model1` / `single_model2` produce the individual anti-aging
probabilities P_a and P_b for the two compounds of a pair; `combination_model`,
fed the averaged D1 descriptor vector of the pair, produces P_ab, the predicted
probability for the combined profile. All three branches share one architecture
(`CompatModel`) and one trained checkpoint, so every probability entering a
synergy score is read off the same learned decision boundary.
"""
import torch
import torch.nn as nn
from torchvision.models import resnet18


class CompatModel(nn.Module):
    """Single-modality (D1) classifier branch."""

    def __init__(self):
        super(CompatModel, self).__init__()
        self.dense1 = nn.Linear(208, 512)
        self.final_dense = nn.Linear(512, 1024)
        self.f_count = 1
        self.conv = nn.Conv2d(self.f_count, 3, 1)
        self.classifier = resnet18(num_classes=2)
        self.norm1 = nn.BatchNorm1d(512)

    def forward(self, d1_feature):
        x1 = torch.sigmoid(self.dense1(d1_feature))
        x1 = self.norm1(x1)
        x = self.final_dense(x1)
        x = x.view(-1, self.f_count, 32, 32)
        x = self.conv(x)
        x = self.classifier(x)
        return x


class CombinationModel(nn.Module):
    """Two single-compound branches plus a combination branch, all sharing weights."""

    def __init__(self, pretrain_path):
        super(CombinationModel, self).__init__()
        self.single_model1 = CompatModel()
        self.single_model2 = CompatModel()
        self.combination_model = CompatModel()
        state = torch.load(pretrain_path, map_location="cpu")
        self.single_model1.load_state_dict(state)
        self.single_model2.load_state_dict(state)
        self.combination_model.load_state_dict(state)
        self.eval()

    @torch.no_grad()
    def single_prob(self, d1_feature):
        """P(Anti-Aging) for one compound, as a softmax probability in [0, 1]."""
        logits = self.single_model1(d1_feature)
        return torch.softmax(logits, dim=1)[:, 1]

    @torch.no_grad()
    def pair_prob(self, d1_feature_a, d1_feature_b):
        """P(Anti-Aging) for the averaged pair feature, i.e. P_ab."""
        avg = (d1_feature_a + d1_feature_b) / 2
        logits = self.combination_model(avg)
        return torch.softmax(logits, dim=1)[:, 1]
