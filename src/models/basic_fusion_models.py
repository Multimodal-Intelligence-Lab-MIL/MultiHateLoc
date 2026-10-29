import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from .model_factory import ModelFactory


@ModelFactory.register('basic_direct_fusion')
class DirectFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        total_dim = self.video_dim + self.audio_dim + self.text_dim

        self.fusion = nn.Sequential(
            nn.Linear(total_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout)
        )

        self.classifier = nn.Linear(self.hidden_dim, 1)

    def forward(self, video, audio, text, mask=None):
        fused = torch.cat([video, audio, text], dim=-1)

        fused = self.fusion(fused)

        out = self.classifier(fused)
        return torch.sigmoid(out)


@ModelFactory.register('basic_proj_concat_nonlinear_fusion')
class ProjConcatNonLinearFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        self.video_proj = nn.Linear(self.video_dim, self.hidden_dim)
        self.audio_proj = nn.Linear(self.audio_dim, self.hidden_dim)
        self.text_proj = nn.Linear(self.text_dim, self.hidden_dim)

        self.fusion = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout)
        )

        self.classifier = nn.Linear(self.hidden_dim, 1)

    def forward(self, video, audio, text, mask=None):
        v = self.video_proj(video)
        a = self.audio_proj(audio)
        t = self.text_proj(text)

        fused = torch.cat([v, a, t], dim=-1)

        features = self.fusion(fused)

        out = self.classifier(features)

        return torch.sigmoid(out)


@ModelFactory.register('basic_late_fusion')
class LateFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        self.video_branch = nn.Sequential(
            nn.Linear(self.video_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.audio_branch = nn.Sequential(
            nn.Linear(self.audio_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.text_branch = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

    def forward(self, video, audio, text, mask=None):
        video_logits = self.video_branch(video)
        audio_logits = self.audio_branch(audio)
        text_logits = self.text_branch(text)

        video_prob = torch.sigmoid(video_logits)
        audio_prob = torch.sigmoid(audio_logits)
        text_prob = torch.sigmoid(text_logits)

        out = (video_prob + audio_prob + text_prob) / 3

        if mask is not None:
            out = out * mask.unsqueeze(-1)

        return out


@ModelFactory.register('basic_concat_fusion')
class ConcatFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim

        total_dim = self.video_dim + self.audio_dim + self.text_dim

        self.classifier = nn.Linear(total_dim, 1)

    def forward(self, video, audio, text, mask=None):
        fused = torch.cat([video, audio, text], dim=-1)

        out = self.classifier(fused)

        return torch.sigmoid(out)


class ConcatProjFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        total_dim = self.video_dim + self.audio_dim + self.text_dim

        self.projection = nn.Linear(total_dim, self.hidden_dim)

        self.classifier = nn.Linear(self.hidden_dim, 1)

    def forward(self, video, audio, text, mask=None):
        fused = torch.cat([video, audio, text], dim=-1)

        projected = self.projection(fused)

        out = self.classifier(projected)

        return torch.sigmoid(out)


class ConcatNormProjFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        total_dim = self.video_dim + self.audio_dim + self.text_dim

        self.projection = nn.Linear(total_dim, self.hidden_dim)

        self.norm = nn.LayerNorm(self.hidden_dim)

        self.classifier = nn.Linear(self.hidden_dim, 1)

    def forward(self, video, audio, text, mask=None):
        fused = torch.cat([video, audio, text], dim=-1)

        projected = self.projection(fused)

        normalized = self.norm(projected)

        out = self.classifier(normalized)

        return torch.sigmoid(out)


class ConcatNonLinearFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        total_dim = self.video_dim + self.audio_dim + self.text_dim

        self.projection = nn.Sequential(
            nn.Linear(total_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout)
        )

        self.classifier = nn.Linear(self.hidden_dim, 1)

    def forward(self, video, audio, text, mask=None):
        fused = torch.cat([video, audio, text], dim=-1)

        features = self.projection(fused)

        out = self.classifier(features)

        return torch.sigmoid(out)


class ProjConcatFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        self.video_proj = nn.Linear(self.video_dim, self.hidden_dim)
        self.audio_proj = nn.Linear(self.audio_dim, self.hidden_dim)
        self.text_proj = nn.Linear(self.text_dim, self.hidden_dim)

        self.classifier = nn.Linear(self.hidden_dim * 3, 1)

    def forward(self, video, audio, text, mask=None):
        v = self.video_proj(video)
        a = self.audio_proj(audio)
        t = self.text_proj(text)

        fused = torch.cat([v, a, t], dim=-1)

        out = self.classifier(fused)

        return torch.sigmoid(out)


class ProjNonLinearConcatFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        self.video_proj = nn.Sequential(
            nn.Linear(self.video_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout)
        )
        self.audio_proj = nn.Sequential(
            nn.Linear(self.audio_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout)
        )
        self.text_proj = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout)
        )

        self.classifier = nn.Linear(self.hidden_dim * 3, 1)

    def forward(self, video, audio, text, mask=None):
        v = self.video_proj(video)
        a = self.audio_proj(audio)
        t = self.text_proj(text)

        fused = torch.cat([v, a, t], dim=-1)

        out = self.classifier(fused)

        return torch.sigmoid(out)


@ModelFactory.register('basic_late_fusion_with_logit_weights')
class LateFusionWithLogitWeights(LateFusion):
    def __init__(self, config):
        super().__init__(config)

        self.modality_weights = nn.Parameter(torch.ones(3) / 3)

        self.temperature = nn.Parameter(torch.ones(1))

        self.register_buffer('last_weights_modality', torch.ones(3) / 3)
        self.register_buffer('last_pred_clip', torch.zeros(1))

    def forward(self, video, audio, text, mask=None):
        video_logits = self.video_branch(video)
        audio_logits = self.audio_branch(audio)
        text_logits = self.text_branch(text)

        weights = F.softmax(self.modality_weights / self.temperature, dim=0)

        frame_logits = (weights[0] * video_logits +
                       weights[1] * audio_logits +
                       weights[2] * text_logits)

        frame_preds = torch.sigmoid(frame_logits)

        if mask is not None:
            frame_preds = frame_preds * mask.unsqueeze(-1)

        self.last_weights_modality = weights.detach()
        self.last_pred_clip = frame_preds.detach().mean(dim=1)

        return frame_preds


@ModelFactory.register('basic_late_fusion_with_prob_weights')
class LateFusionWithProbWeights(LateFusion):
    def __init__(self, config):
        super().__init__(config)

        self.modality_weights = nn.Parameter(torch.ones(3) / 3)

        self.temperature = nn.Parameter(torch.ones(1))

        self.register_buffer('last_weights_modality', torch.ones(3) / 3)
        self.register_buffer('last_pred_clip', torch.zeros(1))

    def forward(self, video, audio, text, mask=None):
        video_prob = torch.sigmoid(self.video_branch(video))
        audio_prob = torch.sigmoid(self.audio_branch(audio))
        text_prob = torch.sigmoid(self.text_branch(text))

        weights = F.softmax(self.modality_weights / self.temperature, dim=0)

        frame_preds = (weights[0] * video_prob +
                      weights[1] * audio_prob +
                      weights[2] * text_prob)

        if mask is not None:
            frame_preds = frame_preds * mask.unsqueeze(-1)

        self.last_weights_modality = weights.detach()
        self.last_pred_clip = frame_preds.detach().mean(dim=1)

        return frame_preds


@ModelFactory.register('basic_late_fusion_with_FeatureAndLogitAttention_weights')
class LateFusionWithFeatureAndLogitAttentionWeights(LateFusion):
    def __init__(self, config):
        super().__init__(config)

        self.video_feat_proj = nn.Linear(self.video_dim, self.hidden_dim)
        self.audio_feat_proj = nn.Linear(self.audio_dim, self.hidden_dim)
        self.text_feat_proj = nn.Linear(self.text_dim, self.hidden_dim)

        self.feat_attention = nn.Linear(self.hidden_dim * 3, 3)
        self.pred_attention = nn.Linear(3, 3)

        self.attention_gate = nn.Parameter(torch.ones(1))
        self.temperature = nn.Parameter(torch.ones(1))

        self.register_buffer('last_weights_feat', torch.ones(3) / 3)
        self.register_buffer('last_weights_pred', torch.ones(3) / 3)
        self.register_buffer('last_weights_final', torch.ones(3) / 3)
        self.register_buffer('last_pred_clip', torch.zeros(1))

    def forward(self, video, audio, text, mask=None):
        batch_size, seq_len = video.shape[:2]

        v_feat = self.video_feat_proj(video)
        a_feat = self.audio_feat_proj(audio)
        t_feat = self.text_feat_proj(text)

        feat_cat = torch.cat([v_feat, a_feat, t_feat], dim=-1)
        feat_weights = self.feat_attention(feat_cat)
        feat_weights = F.softmax(feat_weights / self.temperature, dim=-1)

        video_logits = self.video_branch(video)
        audio_logits = self.audio_branch(audio)
        text_logits = self.text_branch(text)

        pred_cat = torch.cat([video_logits, audio_logits, text_logits], dim=-1)
        pred_weights = self.pred_attention(pred_cat)
        pred_weights = F.softmax(pred_weights / self.temperature, dim=-1)

        gate = torch.sigmoid(self.attention_gate)
        final_weights = gate * feat_weights + (1 - gate) * pred_weights

        final_logits = (final_weights[..., 0:1] * video_logits +
                       final_weights[..., 1:2] * audio_logits +
                       final_weights[..., 2:3] * text_logits)

        frame_preds = torch.sigmoid(final_logits)

        if mask is not None:
            frame_preds = frame_preds * mask.unsqueeze(-1)

        with torch.no_grad():
            self.last_weights_feat = feat_weights.mean(dim=(0,1))
            self.last_weights_pred = pred_weights.mean(dim=(0,1))
            self.last_weights_final = final_weights.mean(dim=(0,1))
            self.last_pred_clip = frame_preds.mean(dim=1)

        return frame_preds
