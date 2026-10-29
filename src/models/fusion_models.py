import torch
import torch.nn as nn
import torch.nn.functional as F
from .model_factory import ModelFactory


@ModelFactory.register('simple_fusion')
class SimpleFusion(nn.Module):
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
        fused = self.fusion(fused)

        return torch.sigmoid(self.classifier(fused))

@ModelFactory.register('early_fusion')
class EarlyFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        self.video_proj = nn.Linear(self.video_dim, self.hidden_dim)
        self.audio_proj = nn.Linear(self.audio_dim, self.hidden_dim)
        self.text_proj = nn.Linear(self.text_dim, self.hidden_dim)

        self.shared_encoder = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim * 2),
            nn.LayerNorm(self.hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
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

        features = self.shared_encoder(fused)

        out = self.classifier(features)
        return torch.sigmoid(out)

@ModelFactory.register('intra_modal_attention')
class IntraModalAttentionFusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        self.video_proj = nn.Linear(self.video_dim, self.hidden_dim)
        self.audio_proj = nn.Linear(self.audio_dim, self.hidden_dim)
        self.text_proj = nn.Linear(self.text_dim, self.hidden_dim)

        self.video_norm = nn.LayerNorm(self.hidden_dim)
        self.audio_norm = nn.LayerNorm(self.hidden_dim)
        self.text_norm = nn.LayerNorm(self.hidden_dim)

        self.dropout = nn.Dropout(config.model.dropout)

        self.temporal_attn = nn.ModuleDict({
            'video': nn.MultiheadAttention(self.hidden_dim, 8, batch_first=True),
            'audio': nn.MultiheadAttention(self.hidden_dim, 8, batch_first=True),
            'text': nn.MultiheadAttention(self.hidden_dim, 8, batch_first=True)
        })

        self.fusion = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout)
        )

        self.classifier = nn.Linear(self.hidden_dim, 1)

        self.attention_weights = {}

    def forward(self, video, audio, text, mask=None):
        v = self.video_proj(video)
        a = self.audio_proj(audio)
        t = self.text_proj(text)

        v = self.video_norm(v)
        a = self.audio_norm(a)
        t = self.text_norm(t)

        attn_mask = ~mask if mask is not None else None

        v_att, v_weights = self.temporal_attn['video'](
            query=v,
            key=v,
            value=v,
            key_padding_mask=attn_mask
        )
        v_att = v + self.dropout(v_att)

        a_att, a_weights = self.temporal_attn['audio'](
            query=a,
            key=a,
            value=a,
            key_padding_mask=attn_mask
        )
        a_att = a + self.dropout(a_att)

        t_att, t_weights = self.temporal_attn['text'](
            query=t,
            key=t,
            value=t,
            key_padding_mask=attn_mask
        )
        t_att = t + self.dropout(t_att)

        self.attention_weights = {
            'video': v_weights,
            'audio': a_weights,
            'text': t_weights
        }

        fused = torch.cat([v_att, a_att, t_att], dim=-1)

        fused = self.fusion(fused)
        out = self.classifier(fused)

        if mask is not None:
            out = out * mask.unsqueeze(-1)

        return torch.sigmoid(out)

@ModelFactory.register('cross_modal_fusion')
class CrossModalFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        self.video_proj = nn.Linear(self.video_dim, self.hidden_dim)
        self.audio_proj = nn.Linear(self.audio_dim, self.hidden_dim)
        self.text_proj = nn.Linear(self.text_dim, self.hidden_dim)

        self.temporal_attn = nn.ModuleDict({
            'video': nn.MultiheadAttention(self.hidden_dim, 8, batch_first=True),
            'audio': nn.MultiheadAttention(self.hidden_dim, 8, batch_first=True),
            'text': nn.MultiheadAttention(self.hidden_dim, 8, batch_first=True)
        })

        self.cross_attn = nn.ModuleDict({
            'v2a': nn.MultiheadAttention(self.hidden_dim, 8, batch_first=True),
            'v2t': nn.MultiheadAttention(self.hidden_dim, 8, batch_first=True),
            'a2t': nn.MultiheadAttention(self.hidden_dim, 8, batch_first=True)
        })

        self.fusion = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout)
        )

        self.classifier = nn.Linear(self.hidden_dim, 1)

        self.attention_weights = {}

    def forward(self, video, audio, text, mask=None):
        v = self.video_proj(video)
        a = self.audio_proj(audio)
        t = self.text_proj(text)

        v, v_temp_weights = self.temporal_attn['video'](v, v, v, key_padding_mask=mask)
        a, a_temp_weights = self.temporal_attn['audio'](a, a, a, key_padding_mask=mask)
        t, t_temp_weights = self.temporal_attn['text'](t, t, t, key_padding_mask=mask)

        v2a, v2a_weights = self.cross_attn['v2a'](v, a, a, key_padding_mask=mask)
        v2t, v2t_weights = self.cross_attn['v2t'](v, t, t, key_padding_mask=mask)
        a2t, a2t_weights = self.cross_attn['a2t'](a, t, t, key_padding_mask=mask)

        self.attention_weights = {
            'temporal': {
                'video': v_temp_weights,
                'audio': a_temp_weights,
                'text': t_temp_weights
            },
            'cross_modal': {
                'v2a': v2a_weights,
                'v2t': v2t_weights,
                'a2t': a2t_weights
            }
        }

        v_fused = v + v2a + v2t
        a_fused = a + a2t
        t_fused = t

        fused = torch.cat([v_fused, a_fused, t_fused], dim=-1)
        fused = self.fusion(fused)

        return torch.sigmoid(self.classifier(fused))

@ModelFactory.register('late_fusion')
class LateFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        self.video_branch = nn.Sequential(
            nn.Linear(self.video_dim, self.hidden_dim * 2),
            nn.LayerNorm(self.hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.audio_branch = nn.Sequential(
            nn.Linear(self.audio_dim, self.hidden_dim * 2),
            nn.LayerNorm(self.hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.text_branch = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim * 2),
            nn.LayerNorm(self.hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.modality_weights = nn.Parameter(torch.ones(3))

    def forward(self, video, audio, text, mask=None):
        v_logits = self.video_branch(video)
        a_logits = self.audio_branch(audio)
        t_logits = self.text_branch(text)

        weights = F.softmax(self.modality_weights, dim=0)

        final_logits = (
            weights[0] * v_logits +
            weights[1] * a_logits +
            weights[2] * t_logits
        )

        return torch.sigmoid(final_logits)

@ModelFactory.register('temporal_attention_fusion')
class TemporalAttentionFusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        self.video_proj = nn.Linear(self.video_dim, self.hidden_dim)
        self.audio_proj = nn.Linear(self.audio_dim, self.hidden_dim)
        self.text_proj = nn.Linear(self.text_dim, self.hidden_dim)

        self.temporal_attention = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(self.hidden_dim // 2, 1)
        )

        self.fusion = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.attention_weights = {}

    def compute_temporal_attention(self, x):
        attn_weights = self.temporal_attention(x)
        attn_weights = F.softmax(attn_weights, dim=1)
        return attn_weights

    def forward(self, video, audio, text, mask=None):
        v = self.video_proj(video)
        a = self.audio_proj(audio)
        t = self.text_proj(text)

        v_attn = self.compute_temporal_attention(v)
        a_attn = self.compute_temporal_attention(a)
        t_attn = self.compute_temporal_attention(t)

        self.attention_weights = {
            'video': v_attn,
            'audio': a_attn,
            'text': t_attn
        }

        v = v * v_attn
        a = a * a_attn
        t = t * t_attn

        fused = torch.cat([v, a, t], dim=-1)
        out = self.fusion(fused)

        return torch.sigmoid(out)

@ModelFactory.register('self_attention_fusion')
class SelfAttentionFusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        self.video_proj = nn.Linear(self.video_dim, self.hidden_dim)
        self.audio_proj = nn.Linear(self.audio_dim, self.hidden_dim)
        self.text_proj = nn.Linear(self.text_dim, self.hidden_dim)

        self.self_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=8,
            dropout=config.model.dropout,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(self.hidden_dim)
        self.norm2 = nn.LayerNorm(self.hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim * 4, self.hidden_dim)
        )

        self.fusion = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.attention_weights = {}

    def forward(self, video, audio, text, mask=None):
        v = self.video_proj(video)
        a = self.audio_proj(audio)
        t = self.text_proj(text)

        v_att, v_weights = self.self_attention(v, v, v, key_padding_mask=mask)
        a_att, a_weights = self.self_attention(a, a, a, key_padding_mask=mask)
        t_att, t_weights = self.self_attention(t, t, t, key_padding_mask=mask)

        v = self.norm1(v + v_att)
        a = self.norm1(a + a_att)
        t = self.norm1(t + t_att)

        v = self.norm2(v + self.ffn(v))
        a = self.norm2(a + self.ffn(a))
        t = self.norm2(t + self.ffn(t))

        self.attention_weights = {
            'video': v_weights,
            'audio': a_weights,
            'text': t_weights
        }

        fused = torch.cat([v, a, t], dim=-1)
        out = self.fusion(fused)

        return torch.sigmoid(out)

@ModelFactory.register('transformer_fusion')
class TransformerFusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim

        self.video_proj = nn.Linear(self.video_dim, self.hidden_dim)
        self.audio_proj = nn.Linear(self.audio_dim, self.hidden_dim)
        self.text_proj = nn.Linear(self.text_dim, self.hidden_dim)

        self.pos_encoder = nn.Parameter(torch.zeros(1, 1000, self.hidden_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=8,
            dim_feedforward=self.hidden_dim * 4,
            dropout=config.model.dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)

        self.modality_embeddings = nn.Parameter(torch.zeros(3, self.hidden_dim))

        self.fusion = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(self.hidden_dim, 1)
        )

        self.attention_weights = {}

    def forward(self, video, audio, text, mask=None):
        B, T, _ = video.shape

        v = self.video_proj(video)
        a = self.audio_proj(audio)
        t = self.text_proj(text)

        pos_emb = self.pos_encoder[:, :T, :]
        v = v + pos_emb + self.modality_embeddings[0]
        a = a + pos_emb + self.modality_embeddings[1]
        t = t + pos_emb + self.modality_embeddings[2]

        x = torch.cat([v, a, t], dim=1)
        if mask is not None:
            mask = mask.repeat(1, 3)

        out = self.transformer(x, src_key_padding_mask=mask)

        v_out, a_out, t_out = torch.split(out, T, dim=1)

        fused = torch.cat([v_out, a_out, t_out], dim=-1)
        out = self.fusion(fused)

        return torch.sigmoid(out)

@ModelFactory.register('progressive_fusion')
class ProgressiveFusion(nn.Module):
    def __init__(self, config, version="v1"):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim
        self.version = version

        if version == "v1":
            total_dim = self.video_dim + self.audio_dim + self.text_dim
            self.classifier = nn.Linear(total_dim, 1)

        elif version == "v2":
            self.video_proj = nn.Linear(self.video_dim, self.hidden_dim)
            self.audio_proj = nn.Linear(self.audio_dim, self.hidden_dim)
            self.text_proj = nn.Linear(self.text_dim, self.hidden_dim)
            self.classifier = nn.Linear(self.hidden_dim * 3, 1)

        elif version == "v3":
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
        else:
            raise ValueError(f"Unknown version: {version}")

    def forward(self, video, audio, text, mask=None):
        if self.version == "v1":
            fused = torch.cat([video, audio, text], dim=-1)

        elif self.version == "v2":
            v = self.video_proj(video)
            a = self.audio_proj(audio)
            t = self.text_proj(text)
            fused = torch.cat([v, a, t], dim=-1)

        elif self.version == "v3":
            v = self.video_proj(video)
            a = self.audio_proj(audio)
            t = self.text_proj(text)
            fused = torch.cat([v, a, t], dim=-1)
            fused = self.fusion(fused)

        out = self.classifier(fused)
        return torch.sigmoid(out)

@ModelFactory.register('unified_cross_attention_v1')
class UnifiedCrossAttentionFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim
        self.num_heads = config.model.num_heads

        self.video_proj = nn.Linear(self.video_dim, self.hidden_dim)
        self.audio_proj = nn.Linear(self.audio_dim, self.hidden_dim)
        self.text_proj = nn.Linear(self.text_dim, self.hidden_dim)

        self.norm_v = nn.LayerNorm(self.hidden_dim)
        self.norm_a = nn.LayerNorm(self.hidden_dim)
        self.norm_t = nn.LayerNorm(self.hidden_dim)

        total_dim = self.hidden_dim * 3
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=total_dim,
            num_heads=self.num_heads,
            dropout=config.model.dropout,
            batch_first=True
        )

        self.output_proj = nn.Linear(total_dim, total_dim)
        self.output_norm = nn.LayerNorm(total_dim)

        self.fusion = nn.Sequential(
            nn.Linear(total_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.model.dropout)
        )

        self.classifier = nn.Linear(self.hidden_dim, 1)

        self.attention_weights = None

    def forward(self, video, audio, text, mask=None):
        batch_size, seq_len = video.shape[:2]

        v = self.norm_v(self.video_proj(video))
        a = self.norm_a(self.audio_proj(audio))
        t = self.norm_t(self.text_proj(text))

        fused = torch.cat([v, a, t], dim=-1)

        attn_mask = None if mask is None else ~mask

        attended_features, attention_weights = self.cross_attention(
            fused, fused, fused,
            key_padding_mask=attn_mask,
            need_weights=True,
            average_attn_weights=True
        )

        self.attention_weights = attention_weights

        attended_features = self.output_norm(attended_features + self.output_proj(attended_features))

        fused_features = self.fusion(attended_features)

        frame_scores = torch.sigmoid(self.classifier(fused_features))

        if mask is not None:
            frame_scores = frame_scores * mask.unsqueeze(-1)
        video_scores = torch.mean(frame_scores, dim=1)

        return {
            'frame_scores': frame_scores,
            'video_scores': video_scores,
            'attention_weights': attention_weights
        }

    def visualize_attention(self, output_dir, file_name="attention.png"):
        if self.attention_weights is None:
            print("No attention weights available. Please run forward pass first.")
            return

        import matplotlib.pyplot as plt
        import numpy as np

        attention = self.attention_weights.detach().cpu().numpy()
        avg_attention = np.mean(attention, axis=0)

        plt.figure(figsize=(10, 8))
        plt.imshow(avg_attention, cmap="viridis")
        plt.colorbar()
        plt.title("Unified Cross-Attention Weights")
        plt.xlabel("Key Frames")
        plt.ylabel("Query Frames")
        plt.savefig(f"{output_dir}/{file_name}")
        plt.close()

    def get_modality_contribution(self):
        if self.attention_weights is None:
            print("No attention weights available. Please run forward pass first.")
            return None

        weights = self.attention_weights.detach().cpu()
        seq_len = weights.size(1)
        modality_len = seq_len // 3

        contribution = {
            'audio': weights[:, :modality_len, :].mean().item(),
            'text': weights[:, modality_len:2*modality_len, :].mean().item(),
            'video': weights[:, 2*modality_len:, :].mean().item()
        }

        total = sum(contribution.values())
        contribution = {k: v/total for k, v in contribution.items()}

        return contribution


@ModelFactory.register('temporal_fusion')
class TemporalFusionAlias(TemporalAttentionFusion):
    pass

@ModelFactory.register('self_attention')
class SelfAttentionAlias(SelfAttentionFusion):
    pass

@ModelFactory.register('transformer')
class TransformerAlias(TransformerFusion):
    pass
