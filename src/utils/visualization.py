import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import Dict, List, Tuple, Optional, Union


class AttentionVisualizer:
    def __init__(self, config):
        self.config = config
        self.vis_dir = os.path.join(config.work_dir.inference.visualization_dir)
        os.makedirs(self.vis_dir, exist_ok=True)

    def plot_temporal_attention(self, model, batch_idx=0):
        if not hasattr(model, 'attention_weights'):
            return

        weights = model.attention_weights
        if 'temporal' in weights:
            weights = weights['temporal']

        plt.figure(figsize=(15, 5))
        for i, (modality, attn) in enumerate(weights.items()):
            plt.subplot(1, 3, i+1)
            sns.heatmap(attn[batch_idx].cpu().numpy(),
                       cmap='viridis')
            plt.title(f'{modality} Temporal Attention')

        plt.tight_layout()
        plt.savefig(os.path.join(self.vis_dir, 'temporal_attention.png'))
        plt.close()

    def plot_cross_modal_attention(self, model, batch_idx=0):
        if not hasattr(model, 'attention_weights'):
            return

        weights = model.attention_weights
        if 'cross_modal' in weights:
            weights = weights['cross_modal']

        plt.figure(figsize=(15, 5))
        for i, (pair, attn) in enumerate(weights.items()):
            plt.subplot(1, 3, i+1)
            sns.heatmap(attn[batch_idx].cpu().numpy(),
                       cmap='viridis')
            plt.title(f'{pair} Cross-Modal Attention')

        plt.tight_layout()
        plt.savefig(os.path.join(self.vis_dir, 'cross_modal_attention.png'))
        plt.close()

    def plot_modality_contribution(self, results):
        plt.figure(figsize=(8, 6))
        modalities = list(results.keys())
        scores = [results[m] for m in modalities]

        plt.bar(modalities, scores)
        plt.title('Modality Contribution Analysis')
        plt.ylabel('Frame-AP Score')
        plt.ylim(0, 1)

        plt.savefig(os.path.join(self.vis_dir, 'modality_contribution.png'))
        plt.close()

class FeatureVisualizer:
    def __init__(self, config, logger=None):
        self.config = config
        self.logger = logger

        if not hasattr(config.visualization, 'save_interval'):
            config.visualization.save_interval = max(1, config.training.max_epochs // 10)

    def save_features_for_visualization(
            self,
            features: Dict[str, Union[torch.Tensor, List[torch.Tensor]]],
            video_names: List[str],
            epoch: int,
            split: str,
            predictions: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
            labels: Optional[torch.Tensor] = None,
            frame_labels: Optional[List[torch.Tensor]] = None,
            model_outputs: Optional[Dict[str, List[torch.Tensor]]] = None,
            sequence_lengths: Optional[List[int]] = None,
            masks: Optional[torch.Tensor] = None,
            checkpoint_manager=None):
        should_save = False

        if checkpoint_manager and checkpoint_manager.is_best_flag:
            if self.logger:
                self.logger.info("checkpoint_manager.is_best_flag(): 验证集上性能最好的epoch，也保存")
            should_save = True

            viz_data_dir = os.path.join(self.config.work_dir.base, 'viz_data')
            best_epoch_file = os.path.join(viz_data_dir, 'best_epoch.txt')
            if os.path.exists(best_epoch_file):
                with open(best_epoch_file, 'r') as f:
                    old_best_epoch = int(f.read().strip())
                    old_best_dir = os.path.join(viz_data_dir, f'epoch_{old_best_epoch}')
                    if os.path.exists(old_best_dir):
                        import shutil
                        shutil.rmtree(old_best_dir)

            os.makedirs(viz_data_dir, exist_ok=True)
            with open(best_epoch_file, 'w') as f:
                f.write(str(epoch))

        if epoch == self.config.training.max_epochs - 1:
            if self.logger:
                self.logger.info("epoch == self.config.training.max_epochs - 1: 最后一个epoch，也保存")
            should_save = True

        if epoch % self.config.visualization.save_interval == 0:
            if self.logger:
                self.logger.info("epoch % self.config.visualization.save_interval == 0: 指定保存的epoch，也保存")
            should_save = True

        if not should_save:
            return

        save_dir = os.path.join(self.config.work_dir.base, 'viz_data', f'epoch_{epoch}', split)
        os.makedirs(save_dir, exist_ok=True)

        features_dict = {}

        for feat_name in features:
            if feat_name == 'fused_features':
                continue
            features_dict[feat_name] = features[feat_name]

        if predictions is not None:
            features_dict['predictions'] = predictions

        if labels is not None:
            features_dict['labels'] = labels

        if frame_labels is not None:
            features_dict['frame_labels'] = frame_labels

        if model_outputs is not None:
            for key, value in model_outputs.items():
                if isinstance(value, list):
                    try:
                        features_dict[f'model_outputs_{key}'] = torch.cat(value, dim=0)
                    except:
                        if self.logger:
                            self.logger.warning(f"Failed to concatenate model outputs for {key}")
                        features_dict[f'model_outputs_{key}'] = value
                else:
                    features_dict[f'model_outputs_{key}'] = value

        if sequence_lengths is not None:
            features_dict['sequence_lengths'] = sequence_lengths

        if masks is not None:
            features_dict['masks'] = masks

        features_dict['video_names'] = video_names

        save_path = os.path.join(save_dir, 'features.pt')
        torch.save(features_dict, save_path)
        if self.logger:
            self.logger.info(f"Features saved to {save_path}")

class PredictionVisualizer:
    def __init__(self, config, logger, writer):
        self.config = config
        self.logger = logger
        self.writer = writer

        self.visualization_dir = os.path.join(config.work_dir.base, 'visualizations')
        os.makedirs(self.visualization_dir, exist_ok=True)

        plot_config = getattr(config.visualization, 'tensorboard_plot_config', {})

        self.vis_mode = getattr(plot_config, 'mode', 'fixed_one')
        self.vis_index = getattr(plot_config, 'index', 0)
        self.max_samples = getattr(plot_config, 'max_samples', 9)

        self.sample_indices = self._get_sample_indices()

        self.logger.info(f"Visualization mode: {self.vis_mode}")
        self.logger.info(f"Sample indices to visualize: {self.sample_indices}")

    def _get_sample_indices(self):
        if self.vis_mode == 'fixed_one':
            return [self.vis_index]
        elif self.vis_mode == 'fixed_n':
            return list(range(self.max_samples))
        elif self.vis_mode == 'all':
            return None
        else:
            self.logger.warning(f"Unknown visualization mode: {self.vis_mode}, using 'fixed_one'")
            return [self.vis_index]

    def get_visualization_data(self, epoch_data: dict, batch_idx: int) -> tuple:
        frame_scores = epoch_data['predictions'][batch_idx]
        frame_labels = epoch_data['frame_labels'][batch_idx]
        video_label = torch.cat(epoch_data['labels'], dim=0)[batch_idx:batch_idx+1]
        video_name = epoch_data['video_names'][batch_idx]

        frame_scores_ = frame_scores.unsqueeze(0) if frame_scores.dim() == 1 else frame_scores

        frame_labels_ = frame_labels.unsqueeze(0) if frame_labels.dim() == 0 else frame_labels

        return frame_scores_, frame_labels_ , video_label, video_name

    def create_prediction_figure(self, frame_scores, frame_labels, video_label, video_name):
        fig, ax = plt.subplots(figsize=(24, 6))

        print("frame_scores:", frame_scores.shape)
        print("frame_labels:", frame_labels.shape)

        scores = frame_scores.squeeze().cpu().numpy()
        frames = np.arange(len(scores))
        frame_labels = frame_labels.cpu().numpy()
        video_label_value = video_label.item()

        title = f'Video: {video_name}\nVideo-level Label: {video_label_value}'
        fig.suptitle(title, fontsize=12)

        for i in range(len(frames)):
            if frame_labels[i] == 1:
                ax.axvspan(i-0.5, i+0.5, color='red', alpha=0.2)

        ax.plot(frames, scores, 'b-', label='Frame Predictions', linewidth=2)
        ax.axhline(y=video_label_value, color='r', linestyle='--',
                  label='Video-level Label', linewidth=2)

        ax.set_xlabel('Frame Index')
        ax.set_ylabel('Score')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_ylim(-0.1, 1.1)
        plt.tight_layout()

        return fig

    def add_predictions_to_tensorboard(self, predictions, labels, frame_labels, video_names, epoch):
        if self.vis_mode == 'all':
            indices = range(len(predictions))
        else:
            indices = [idx for idx in self.sample_indices if idx < len(predictions)]

        self.logger.info(f"To visualise samples {self.sample_indices}.")
        self.logger.info(f"Visualizing {len(indices)} samples")

        for idx in indices:
            frame_scores_idx, frame_labels_idx, video_label_idx, video_name_idx = self.get_visualization_data(
                {'predictions': predictions, 'labels': labels,
                 'frame_labels': frame_labels, 'video_names': video_names},
                batch_idx=idx
            )

            fig = self.create_prediction_figure(frame_scores_idx, frame_labels_idx, video_label_idx, video_name_idx)
            self.writer.add_figure(f'Predictions/Sample_{idx}', fig, epoch)
            plt.close(fig)

            k = min(5, len(frame_scores_idx))
            top_k_scores = torch.topk(frame_scores_idx.flatten(), k=k)[0]

            for i, score in enumerate(top_k_scores):
                self.writer.add_scalar(f'Predictions/Sample_{idx}_Top{i+1}_Score',
                                     score.item(), epoch)

            if hasattr(self, '_save_to_file') and self._save_to_file:
                viz_dir = os.path.join(self.visualization_dir, f'epoch_{epoch}')
                os.makedirs(viz_dir, exist_ok=True)
                fig.savefig(os.path.join(viz_dir, f'sample_{idx}_{video_name_idx}.png'))
                plt.close(fig)

    def visualize_predictions(self, predictions, labels, frame_labels, video_names, epoch, is_final_best=False):
        self._save_to_file = is_final_best

        self.add_predictions_to_tensorboard(predictions, labels, frame_labels, video_names, epoch)

        self._save_to_file = False
