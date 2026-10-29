import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels, mask=None):
        if mask is not None:
            features = features[mask]
            labels = labels[mask]

        hate_mask = labels == 1
        non_hate_mask = labels == 0

        hate_features = features[hate_mask]
        non_hate_features = features[non_hate_mask]

        if hate_features.size(0) == 0 or non_hate_features.size(0) == 0:
            return torch.tensor(0.0).to(features.device)

        hate_features = F.normalize(hate_features, dim=-1)
        non_hate_features = F.normalize(non_hate_features, dim=-1)

        similarity = torch.mm(hate_features, non_hate_features.t())
        similarity = similarity / self.temperature

        labels = torch.arange(similarity.size(0)).to(features.device)

        return F.cross_entropy(similarity, labels)

class MultiModalContrastiveLoss(BasicContrastiveLoss):
    def __init__(self, temperature=0.07):
        super().__init__(temperature)

    def forward(self, modal_features_dict, labels, mask=None):
        total_loss = 0
        n_modalities = len(modal_features_dict)

        for modal_name, features in modal_features_dict.items():
            modal_loss = super().forward(features, labels, mask)
            total_loss += modal_loss

        modalities = list(modal_features_dict.keys())
        for i in range(n_modalities):
            for j in range(i+1, n_modalities):
                modal_i = modalities[i]
                modal_j = modalities[j]

                features_i = modal_features_dict[modal_i]
                features_j = modal_features_dict[modal_j]

                if mask is not None:
                    features_i = features_i[mask]
                    features_j = features_j[mask]

                features_i = F.normalize(features_i, dim=-1)
                features_j = F.normalize(features_j, dim=-1)

                cross_similarity = torch.mm(features_i, features_j.t())
                cross_similarity = cross_similarity / self.temperature

                labels = torch.arange(features_i.size(0)).to(features_i.device)

                cross_modal_loss = F.cross_entropy(cross_similarity, labels)
                total_loss += cross_modal_loss

        return total_loss / (n_modalities * (n_modalities + 1) / 2)
