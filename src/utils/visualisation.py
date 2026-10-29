import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np
from sklearn.metrics import confusion_matrix
import logging

class TrainingVisualizer:
    def __init__(self, config: Any, writer: Optional[Any] = None):
        self.config = config
        self.writer = writer
        self.logger = logging.getLogger('train')

    def log_loss_lr(self,
                    loss: float,
                    lr: float,
                    step: int,
                    mode: str = 'train'):
        if self.writer:
            prefix = f'{mode}/'
            self.writer.add_scalar(f'{prefix}loss', loss, step)
            if mode == 'train':
                self.writer.add_scalar(f'{prefix}learning_rate', lr, step)

    def plot_confusion_matrix(self,
                            labels: torch.Tensor,
                            predictions: torch.Tensor,
                            step: int,
                            mode: str = 'val'):
        if self.writer:
            cm = confusion_matrix(
                labels.cpu().numpy(),
                (predictions.cpu() > 0.5).numpy()
            )

            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)

            ax.set_xlabel('Predicted Label')
            ax.set_ylabel('True Label')
            ax.set_title('Confusion Matrix')
            ax.set_xticklabels(['Non-Hate', 'Hate'])
            ax.set_yticklabels(['Non-Hate', 'Hate'])

            prefix = f'{mode}/'
            self.writer.add_figure(f'{prefix}confusion_matrix', fig, step)
            plt.close(fig)

    def cleanup(self):
        plt.close('all')

    def plot_prediction_distribution(self,
                                predictions: torch.Tensor,
                                step: int,
                                mode: str = 'val'):
        if self.writer:
            if isinstance(predictions, torch.Tensor):
                predictions = predictions.cpu().numpy()

            fig, ax = plt.subplots(figsize=(8, 6))

            sns.histplot(predictions, bins=20, ax=ax, color='skyblue', edgecolor='black')

            ax.axvline(x=0.5, color='red', linestyle='--', label='Decision Threshold')

            ax.grid(True, alpha=0.3)

            ax.set_xlabel('Prediction Probability')
            ax.set_ylabel('Count')
            ax.set_title('Model Prediction Distribution')
            ax.legend()

            prefix = f'{mode}/'
            self.writer.add_figure(f'{prefix}prediction_distribution', fig, step)
            plt.close(fig)

    def log_attention_weights(self,
                            attention_weights: Dict[str, torch.Tensor],
                            step: int,
                            mode: str = 'train'):
        if self.writer:
            prefix = f'{mode}/attention/'

            if 'modality_attention' in attention_weights:
                weights = attention_weights['modality_attention']
                if isinstance(weights, torch.Tensor):
                    if weights.dim() > 2:
                        weights = weights.mean(0)

                    fig, ax = plt.subplots(figsize=(10, 6))
                    sns.heatmap(weights.cpu().numpy(),
                              cmap='YlOrRd',
                              xticklabels=range(weights.shape[1]),
                              yticklabels=['Video', 'Audio', 'Text'],
                              ax=ax)
                    ax.set_xlabel('Time Step')
                    ax.set_ylabel('Modality')
                    ax.set_title('Modality Attention Weights')

                    self.writer.add_figure(f'{prefix}modality_attention', fig, step)
                    plt.close(fig)

                    avg_weights = weights.mean(1)
                    for i, modality in enumerate(['Video', 'Audio', 'Text']):
                        self.writer.add_scalar(f'{prefix}avg_{modality.lower()}_weight',
                                            avg_weights[i].item(),
                                            step)

    def plot_frame_predictions(self, frame_scores, frame_labels=None, save_path=None):
        import matplotlib.pyplot as plt

        plt.figure(figsize=(15, 5))

        plt.plot(frame_scores.cpu().numpy(), label='Predictions', color='blue', alpha=0.7)

        if frame_labels is not None:
            plt.plot(frame_labels.cpu().numpy(), label='Ground Truth', color='red', alpha=0.5)

        plt.xlabel('Frame Index')
        plt.ylabel('Score')
        plt.title('Frame-level Predictions with Temporal Smooth Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path)
        plt.close()
