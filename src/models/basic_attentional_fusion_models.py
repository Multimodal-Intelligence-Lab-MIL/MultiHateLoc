import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass


@dataclass
class BasicAttentionalFusionConfig:
    video_dim: int
    audio_dim: int
    text_dim: int
    hidden_dim: int = 128
    dropout: float = 0.1
    temperature: float = 1.0


class TemporalLateFusionWithAttention(nn.Module):
    def __init__(self, config: BasicAttentionalFusionConfig):
        super().__init__()
        self.video_dim = config.video_dim
        self.audio_dim = config.audio_dim
        self.text_dim = config.text_dim
        self.hidden_dim = config.hidden_dim

        self.video_encoder = ModalityFeatureExtractor(self.video_dim, self.hidden_dim)
        self.audio_encoder = ModalityFeatureExtractor(self.audio_dim, self.hidden_dim)
        self.text_encoder = ModalityFeatureExtractor(self.text_dim, self.hidden_dim)

        self.video_audio_attn = CrossModalAttention(self.hidden_dim)
        self.video_text_attn = CrossModalAttention(self.hidden_dim)
        self.audio_text_attn = CrossModalAttention(self.hidden_dim)

        self.temporal_fusion = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 3)
        )

        self.global_weights = nn.Parameter(torch.ones(3) / 3)
        self.temperature = nn.Parameter(torch.ones(1))
        self.weight_gate = nn.Parameter(torch.ones(1))

        self.register_buffer('last_weights_temporal', torch.zeros(1))
        self.register_buffer('last_weights_global', torch.ones(3) / 3)
        self.register_buffer('last_pred_clip', torch.zeros(1))
        self.register_buffer('last_cross_modal_attn', {})

    def forward(self, video: torch.Tensor, audio: torch.Tensor, text: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        video_feat, video_pred = self.video_encoder(video, mask)
        audio_feat, audio_pred = self.audio_encoder(audio, mask)
        text_feat, text_pred = self.text_encoder(text, mask)

        video_audio, va_attn = self.video_audio_attn(video_feat, audio_feat, audio_feat, mask)
        video_text, vt_attn = self.video_text_attn(video_feat, text_feat, text_feat, mask)
        audio_text, at_attn = self.audio_text_attn(audio_feat, text_feat, text_feat, mask)

        self.last_cross_modal_attn = {
            'video_audio': va_attn.detach(),
            'video_text': vt_attn.detach(),
            'audio_text': at_attn.detach()
        }

        enhanced_video = video_feat + video_audio + video_text
        enhanced_audio = audio_feat + video_audio.transpose(1,2) + audio_text
        enhanced_text = text_feat + video_text.transpose(1,2) + audio_text.transpose(1,2)

        concat_feat = torch.cat([enhanced_video, enhanced_audio, enhanced_text], dim=-1)
        temporal_weights = self.temporal_fusion(concat_feat)
        temporal_weights = F.softmax(temporal_weights / self.temperature, dim=-1)

        global_weights = F.softmax(self.global_weights / self.temperature, dim=0)

        gate = torch.sigmoid(self.weight_gate)
        weights = gate * temporal_weights + (1 - gate) * global_weights.view(1, 1, 3)

        frame_preds = (weights[:, :, 0:1] * torch.sigmoid(video_pred) +
                      weights[:, :, 1:2] * torch.sigmoid(audio_pred) +
                      weights[:, :, 2:3] * torch.sigmoid(text_pred))

        if mask is not None:
            frame_preds = frame_preds * mask.unsqueeze(-1)
            weights = weights * mask.unsqueeze(-1)

        self.last_weights_temporal = weights.detach()
        self.last_weights_global = global_weights.detach()
        self.last_pred_clip = frame_preds.detach().mean(dim=1)

        return frame_preds

    def get_attention_weights(self) -> Dict[str, torch.Tensor]:
        return {
            'temporal_weights': self.last_weights_temporal,
            'global_weights': self.last_weights_global,
            'gate': torch.sigmoid(self.weight_gate).detach(),
            'cross_modal_attention': self.last_cross_modal_attn
        }


class LateFusionWithLogitWeights(nn.Module):
    def __init__(self, config: BasicAttentionalFusionConfig):
        super().__init__()

        self.video_dim = config.video_dim
        self.audio_dim = config.audio_dim
        self.text_dim = config.text_dim
        self.hidden_dim = config.hidden_dim
        self.dropout = config.dropout

        self.video_branch = nn.Sequential(
            nn.Linear(self.video_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.audio_branch = nn.Sequential(
            nn.Linear(self.audio_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.text_branch = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.modality_weights = nn.Parameter(torch.ones(3))
        self.temperature = nn.Parameter(torch.ones(1) * config.temperature)

        self.register_buffer('last_weights_modality', torch.zeros(3))
        self.register_buffer('last_pred_clip', torch.zeros(1))

    def forward(self, video: torch.Tensor, audio: torch.Tensor, text: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        video_logits = self.video_branch(video)
        audio_logits = self.audio_branch(audio)
        text_logits = self.text_branch(text)

        weights = F.softmax(self.modality_weights / self.temperature, dim=0)

        frame_preds = (weights[0] * video_logits +
                      weights[1] * audio_logits +
                      weights[2] * text_logits)

        if mask is not None:
            frame_preds = frame_preds * mask.unsqueeze(-1)

        self.last_weights_modality = weights.detach()
        self.last_pred_clip = frame_preds.detach().mean(dim=1)

        return frame_preds


class LateFusionWithProbWeights(nn.Module):
    def __init__(self, config: BasicAttentionalFusionConfig):
        super().__init__()

        self.video_dim = config.video_dim
        self.audio_dim = config.audio_dim
        self.text_dim = config.text_dim
        self.hidden_dim = config.hidden_dim
        self.dropout = config.dropout

        self.video_branch = nn.Sequential(
            nn.Linear(self.video_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.audio_branch = nn.Sequential(
            nn.Linear(self.audio_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.text_branch = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.modality_weights = nn.Parameter(torch.ones(3))
        self.temperature = nn.Parameter(torch.ones(1) * config.temperature)

        self.register_buffer('last_weights_modality', torch.zeros(3))
        self.register_buffer('last_pred_clip', torch.zeros(1))

    def forward(self, video: torch.Tensor, audio: torch.Tensor, text: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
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


def create_model(model_name: str, config: Dict[str, Any]) -> nn.Module:
    fusion_config = BasicAttentionalFusionConfig(
        video_dim=config["dataset"]["modalities"]["video"]["feature_dim"],
        audio_dim=config["dataset"]["modalities"]["audio"]["feature_dim"],
        text_dim=config["dataset"]["modalities"]["text"]["feature_dim"],
        hidden_dim=config["model"].get("hidden_dim", 128),
        dropout=config["model"].get("dropout", 0.1),
        temperature=config["model"].get("temperature", 1.0)
    )

    if model_name == "late_fusion_with_logit_weights":
        return LateFusionWithLogitWeights(fusion_config)
    elif model_name == "late_fusion_with_prob_weights":
        return LateFusionWithProbWeights(fusion_config)
    elif model_name == "temporal_late_fusion_with_attention":
        return TemporalLateFusionWithAttention(fusion_config)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
