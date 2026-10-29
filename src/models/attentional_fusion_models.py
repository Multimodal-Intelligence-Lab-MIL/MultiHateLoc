import os
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt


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


class MultimodalSelfAttentionFusion(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.video_dim = config.dataset.modalities.video.feature_dim
        self.audio_dim = config.dataset.modalities.audio.feature_dim
        self.text_dim = config.dataset.modalities.text.feature_dim
        self.hidden_dim = config.model.hidden_dim
        self.num_heads = getattr(config.model, 'num_heads', 4)
        self.modality_names = ['video', 'audio', 'text']

        self.video_proj = nn.Linear(self.video_dim, self.hidden_dim)
        self.audio_proj = nn.Linear(self.audio_dim, self.hidden_dim)
        self.text_proj = nn.Linear(self.text_dim, self.hidden_dim)

        self.video_norm = nn.LayerNorm(self.hidden_dim)
        self.audio_norm = nn.LayerNorm(self.hidden_dim)
        self.text_norm = nn.LayerNorm(self.hidden_dim)

        self.dropout = nn.Dropout(config.model.dropout)

        self.video_self_attn = nn.MultiheadAttention(
            self.hidden_dim,
            num_heads=self.num_heads,
            batch_first=True
        )
        self.audio_self_attn = nn.MultiheadAttention(
            self.hidden_dim,
            num_heads=self.num_heads,
            batch_first=True
        )
        self.text_self_attn = nn.MultiheadAttention(
            self.hidden_dim,
            num_heads=self.num_heads,
            batch_first=True
        )

        self.cross_attn = nn.MultiheadAttention(
            self.hidden_dim,
            num_heads=self.num_heads,
            batch_first=True
        )

        self.classifier = nn.Linear(self.hidden_dim, 1)

    def compute_self_attention(self, x, attn_module, norm_layer, mask=None):
        x = norm_layer(x)

        attn_output, attn_weights = attn_module(
            query=x,
            key=x,
            value=x,
            need_weights=True,
            key_padding_mask=None if mask is None else ~mask
        )

        attn_output = x + self.dropout(attn_output)

        return attn_output, attn_weights

    def compute_cross_attention(self, query, memory, mask=None):
        attn_output, attn_weights = self.cross_attn(
            query=query,
            key=memory,
            value=memory,
            need_weights=True,
            key_padding_mask=None if mask is None else ~mask.repeat(1, 3)
        )

        attn_output = query + self.dropout(attn_output)

        return attn_output, attn_weights

    def forward(self, video, audio, text, mask=None, return_attn=False):
        video_proj = self.video_proj(video)
        audio_proj = self.audio_proj(audio)
        text_proj = self.text_proj(text)

        video_self, video_self_attn = self.compute_self_attention(
            video_proj, self.video_self_attn, self.video_norm, mask
        )
        audio_self, audio_self_attn = self.compute_self_attention(
            audio_proj, self.audio_self_attn, self.audio_norm, mask
        )
        text_self, text_self_attn = self.compute_self_attention(
            text_proj, self.text_self_attn, self.text_norm, mask
        )

        memory = torch.cat([video_self, audio_self, text_self], dim=1)

        video_cross, video_cross_attn = self.compute_cross_attention(video_self, memory, mask)
        audio_cross, audio_cross_attn = self.compute_cross_attention(audio_self, memory, mask)
        text_cross, text_cross_attn = self.compute_cross_attention(text_self, memory, mask)

        fused_feat = (video_cross + audio_cross + text_cross) / 3

        out = self.classifier(fused_feat)

        if mask is not None:
            out = out * mask.unsqueeze(-1)

        if return_attn:
            attn_weights = {
                'self_attention': {
                    'video': video_self_attn,
                    'audio': audio_self_attn,
                    'text': text_self_attn
                },
                'cross_attention': {
                    'video': video_cross_attn,
                    'audio': audio_cross_attn,
                    'text': text_cross_attn
                }
            }
            return torch.sigmoid(out), attn_weights

        return torch.sigmoid(out)

    def visualize_self_attention(self, attn_weights, modality, time_step=None):
        import matplotlib.pyplot as plt
        import seaborn as sns

        weights = attn_weights['self_attention'][modality][0].cpu().detach()

        if time_step is not None:
            weights = weights[time_step].unsqueeze(0)

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(weights, cmap='YlOrRd', ax=ax)

        title = f'{modality.capitalize()} Self-Attention'
        if time_step is not None:
            title += f' (t={time_step})'
        ax.set_title(title)

        if time_step is not None:
            ax.set_ylabel('Query (t)')
            ax.set_xlabel('Memory Timesteps')
        else:
            ax.set_ylabel('Query Timesteps')
            ax.set_xlabel('Key Timesteps')

        return fig


class UnifiedCrossAttention(nn.Module):
    def __init__(self, dim_audio=128, dim_text=768, dim_video=768, num_heads=4, dropout=0.1):
        super().__init__()
        self.dim_audio = dim_audio
        self.dim_text = dim_text
        self.dim_video = dim_video
        self.dim_total = dim_audio + dim_text + dim_video

        proj_dim = 256
        self.audio_proj = nn.Linear(dim_audio, proj_dim)
        self.text_proj = nn.Linear(dim_text, proj_dim)
        self.video_proj = nn.Linear(dim_video, proj_dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=proj_dim * 3,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(proj_dim * 3)
        self.norm2 = nn.LayerNorm(proj_dim * 3)

        self.ffn = nn.Sequential(
            nn.Linear(proj_dim * 3, proj_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 4, proj_dim * 3)
        )

        self.out_proj_audio = nn.Linear(proj_dim, dim_audio)
        self.out_proj_text = nn.Linear(proj_dim, dim_text)
        self.out_proj_video = nn.Linear(proj_dim, dim_video)

    def forward(self, audio_features, text_features, video_features, mask=None):
        batch_size, seq_len = audio_features.size(0), audio_features.size(1)

        audio_proj = self.audio_proj(audio_features)
        text_proj = self.text_proj(text_features)
        video_proj = self.video_proj(video_features)

        fused_features = torch.cat([audio_proj, text_proj, video_proj], dim=-1)

        if mask is not None:
            attention_mask = mask.unsqueeze(1).unsqueeze(2)
            attention_mask = attention_mask.expand(-1, -1, seq_len, -1)
        else:
            attention_mask = None

        attended_features, attention_weights = self.attention(
            fused_features, fused_features, fused_features,
            key_padding_mask=~mask if mask is not None else None,
            need_weights=True,
            average_attn_weights=False
        )

        fused_features = self.norm1(fused_features + attended_features)

        ffn_output = self.ffn(fused_features)
        fused_features = self.norm2(fused_features + ffn_output)

        proj_dim = fused_features.size(-1) // 3
        audio_fused = fused_features[..., :proj_dim]
        text_fused = fused_features[..., proj_dim:2*proj_dim]
        video_fused = fused_features[..., 2*proj_dim:]

        audio_out = self.out_proj_audio(audio_fused)
        text_out = self.out_proj_text(text_fused)
        video_out = self.out_proj_video(video_fused)

        return audio_out, text_out, video_out, attention_weights

    def visualize_attention(self, attention_weights, seq_len, output_dir, file_name="attention.png"):
        os.makedirs(output_dir, exist_ok=True)

        attention = attention_weights.detach().cpu().numpy()

        avg_attention = np.mean(attention, axis=(0, 1))

        plt.figure(figsize=(10, 8))
        plt.imshow(avg_attention, cmap="viridis")
        plt.colorbar()
        plt.title("Cross-Modal Attention Weights")
        plt.xlabel("Key Frames")
        plt.ylabel("Query Frames")

        proj_dim = seq_len // 3
        plt.axhline(y=proj_dim, color='r', linestyle='-', alpha=0.3)
        plt.axhline(y=2*proj_dim, color='r', linestyle='-', alpha=0.3)
        plt.axvline(x=proj_dim, color='r', linestyle='-', alpha=0.3)
        plt.axvline(x=2*proj_dim, color='r', linestyle='-', alpha=0.3)

        plt.text(-0.1, proj_dim/2, 'Audio', rotation=90, va='center')
        plt.text(-0.1, 1.5*proj_dim, 'Text', rotation=90, va='center')
        plt.text(-0.1, 2.5*proj_dim, 'Video', rotation=90, va='center')

        plt.savefig(os.path.join(output_dir, file_name))
        plt.close()

    def get_modal_contributions(self, attention_weights):
        attention = attention_weights.detach().cpu().numpy()
        avg_attention = np.mean(attention, axis=(0, 1))

        seq_len = avg_attention.shape[0]
        proj_dim = seq_len // 3

        modal_blocks = {
            'audio': avg_attention[:proj_dim, :],
            'text': avg_attention[proj_dim:2*proj_dim, :],
            'video': avg_attention[2*proj_dim:, :]
        }

        total_attention = np.sum(avg_attention)
        contributions = {
            modal: np.sum(block) / total_attention
            for modal, block in modal_blocks.items()
        }

        return contributions
