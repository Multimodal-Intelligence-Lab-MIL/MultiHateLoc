from collections import defaultdict
import os
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple, List, Union
from tqdm import tqdm
import glob
import shutil

from src.utils.metrics import MetricCalculator_WeaklySupervised
from src.utils.setup import ExperimentSetup
from src.utils.checkpointing import CheckpointManager
from tqdm import tqdm
import numpy as np
import os
import matplotlib.pyplot as plt
from collections import defaultdict
import gc
from contextlib import contextmanager
from typing import Dict, List, Tuple, Optional, Union
from torch.cuda.amp import autocast, GradScaler
from src.utils.visualization import PredictionVisualizer, FeatureVisualizer

from src.loss import MILLoss, FrameLevelLoss, MILTemporalSmoothLoss


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

class TrainerExperimental:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.setup = ExperimentSetup(config)

        self.device = torch.device(config.training.device)
        self.model = self.model.to(self.device)

        self.is_fusion_model = config.model.type in [
            "simple_fusion", "early_fusion", "late_fusion",
            "temporal_fusion", "self_attention", "transformer",

            "concat_fusion", "concat_proj_fusion", "concat_norm_proj_fusion",
            "concat_nonlinear_fusion", "proj_concat_fusion",
            "proj_nonlinear_concat_fusion", "proj_concat_nonlinear_fusion",

            "basic_direct_fusion",
            "basic_proj_concat_nonlinear_fusion",
            "basic_late_fusion",
            "advanced_late_fusion",

            "basic_late_fusion_with_logit_weights",
            "basic_late_fusion_with_prob_weights",
            "basic_late_fusion_with_FeatureAndLogitAttention_weights",
        ]

        self.optimizer = self._get_optimizer(config)
        self.loss_fn = self._get_loss_function(config.loss)
        self.scheduler = self._get_scheduler(config)

        self.checkpoint_manager = CheckpointManager(
            save_dir=os.path.join(config.work_dir.base, config.work_dir.train.checkpoint_dir),
            metric_name=config.checkpointing.monitor,
            mode=config.checkpointing.mode,
            max_keep=config.checkpointing.save_top_k
        )

        self.train_metric_calculator = MetricCalculator_WeaklySupervised(config=config)
        self.val_metric_calculator = MetricCalculator_WeaklySupervised(config=config)

        self.visualization_dir = os.path.join(config.work_dir.base, 'visualizations')
        os.makedirs(self.visualization_dir, exist_ok=True)
        self.setup.logger.info(f"Visualizations will be saved to {self.visualization_dir}")

        self.prediction_visualizer = PredictionVisualizer(config, self.setup.logger, self.setup.writer)
        self.feature_visualizer = FeatureVisualizer(config, self.setup.logger)

        if not hasattr(config.visualization, 'save_interval'):
            config.visualization.save_interval = max(1, config.training.max_epochs // 10)

        self.setup.logger.info(f"特征保存配置:")
        self.setup.logger.info(f"- 保存间隔: {config.visualization.save_interval} epochs")

        self.save_viz_data = config.visualization.save_viz_data

        if self.is_fusion_model:
            example_video = torch.randn(1, 10, self.config.dataset.modalities.video.feature_dim).to(self.device)
            example_audio = torch.randn(1, 10, self.config.dataset.modalities.audio.feature_dim).to(self.device)
            example_text = torch.randn(1, 10, self.config.dataset.modalities.text.feature_dim).to(self.device)
            example_input = (example_video, example_audio, example_text)
        else:
            feature_dim = self.config.dataset.modalities[self.config.model.modality].feature_dim
            example_input = torch.randn(1, 10, feature_dim).to(self.device)

        self.setup.log_model_graph(self.model, example_input)

    def train_epoch(self, train_loader, epoch: int):
        self.model.train()
        losses = AverageMeter()
        losses.reset()

        self.train_metric_calculator.reset()

        epoch_data = {
            'features': defaultdict(list),
            'predictions': [],
            'video_names': [],
            'masks': [],
            'labels': [],
            'frame_labels': [],
            'model_outputs': defaultdict(list),
            'sequence_lengths': []
        }

        pbar = tqdm(train_loader, desc='Training')
        for batch_idx, batch in enumerate(pbar):
            batch_features = self._prepare_batch_features(batch)

            sequence_lengths = batch_features['masks'].sum(1).cpu().tolist()
            epoch_data['sequence_lengths'].extend(sequence_lengths)

            predictions, intermediate_features = self._forward_pass(batch_features)

            loss = self._compute_loss(predictions, batch_features, mode='train')
            losses.update(loss.item(), batch_features['masks'].size(0))

            self.optimizer.zero_grad()
            loss.backward()

            if self.config.training.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.clip_grad_norm
                )

            self.optimizer.step()

            video_metrics_batch, frame_metrics_batch = self.train_metric_calculator.evaluate_batch(
                predictions=predictions,
                video_labels=batch_features['labels'],
                frame_labels=batch_features['frame_level_labels'],
                masks=batch_features['masks'],
                video_names=batch[4]
            )

            pbar.set_postfix({'loss': f"{losses.avg:.4f}", 'batch_loss': f"{loss.item():.4f}"})

            global_step = epoch * len(train_loader) + batch_idx + 1

            self.setup.visualizer.log_loss_lr(
                loss=loss.item(),
                lr=self.optimizer.param_groups[0]['lr'],
                step=global_step,
                mode='train'
            )

            if intermediate_features is not None:
                self.setup.visualizer.log_attention_weights(
                    attention_weights=intermediate_features,
                    step=global_step,
                    mode='train'
                )

            for key, value in batch_features.items():
                if key in ['masks', 'labels', 'frame_level_labels']:
                    continue

                if isinstance(value, torch.Tensor):
                    if value.dim() >= 3:
                        for i, length in enumerate(sequence_lengths):
                            epoch_data['features'][key].append(
                                value[i, :length].detach().cpu()
                            )
                    else:
                        epoch_data['features'][key].append(value.detach().cpu())

            for i, length in enumerate(sequence_lengths):
                epoch_data['predictions'].append(predictions[i, :length].detach().cpu())

            epoch_data['video_names'].extend(batch[4])
            epoch_data['labels'].append(batch_features['labels'].detach().cpu())

            for i, length in enumerate(sequence_lengths):
                epoch_data['frame_labels'].append(
                    batch_features['frame_level_labels'][i, :length].detach().cpu()
                )

            if intermediate_features is not None:
                for key, value in intermediate_features.items():
                    if isinstance(value, torch.Tensor):
                        if key in ['cross_attention', 'self_attention']:
                            for i, length in enumerate(sequence_lengths):
                                epoch_data['model_outputs'][key].append(
                                    value[i, :, :length, :length].detach().cpu()
                                )
                        elif key == 'modality_attention':
                            for i, length in enumerate(sequence_lengths):
                                epoch_data['model_outputs'][key].append(
                                    value[i, :, :length].detach().cpu()
                                )
                        else:
                            epoch_data['model_outputs'][key].append(value.detach().cpu())

        if self.save_viz_data:
            self.save_features_for_visualization(
                features=epoch_data['features'],
                video_names=epoch_data['video_names'],
                epoch=epoch,
                split='train',
                predictions=epoch_data['predictions'],
                labels=torch.cat(epoch_data['labels'], dim=0),
                frame_labels=epoch_data['frame_labels'],
                model_outputs=epoch_data['model_outputs'],
                sequence_lengths=epoch_data['sequence_lengths']
            )

        metrics = self.train_metric_calculator.evaluate_epoch()

        if self.scheduler is not None:
            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]
            self.setup.logger.info(f"Current Learning rate: {current_lr}")

        return metrics

    @torch.no_grad()
    def evaluate(self, val_loader, epoch: int):
        self.model.eval()
        losses = AverageMeter()
        losses.reset()

        self.val_metric_calculator.reset()

        epoch_data = {
            'features': defaultdict(list),
            'predictions': [],
            'video_names': [],
            'masks': [],
            'labels': [],
            'frame_labels': [],
            'model_outputs': defaultdict(list),
            'sequence_lengths': []
        }

        pbar = tqdm(val_loader, desc='Evaluating')
        for batch_idx, batch in enumerate(pbar):
            batch_features = self._prepare_batch_features(batch)

            sequence_lengths = batch_features['masks'].sum(1).cpu().tolist()
            epoch_data['sequence_lengths'].extend(sequence_lengths)

            predictions, intermediate_features = self._forward_pass(batch_features)

            loss = self._compute_loss(predictions, batch_features, mode='val')
            losses.update(loss.item(), batch_features['masks'].size(0))

            video_metrics_batch, frame_metrics_batch = self.val_metric_calculator.evaluate_batch(
                predictions=predictions,
                video_labels=batch_features['labels'],
                frame_labels=batch_features['frame_level_labels'],
                masks=batch_features['masks'],
                video_names=batch[4]
            )

            global_step = (epoch - 1) * len(val_loader) + batch_idx + 1
            self.setup.visualizer.log_loss_lr(
                loss=loss.item(),
                lr=self.optimizer.param_groups[0]['lr'],
                step=global_step,
                mode='val'
            )

            if intermediate_features is not None:
                self.setup.visualizer.log_attention_weights(
                    attention_weights=intermediate_features,
                    step=global_step,
                    mode='val'
                )

            for key, value in batch_features.items():
                if key in ['masks', 'labels', 'frame_level_labels']:
                    continue
                if isinstance(value, torch.Tensor):
                    if value.dim() >= 3:
                        for i, length in enumerate(sequence_lengths):
                            epoch_data['features'][key].append(
                                value[i, :length].detach().cpu()
                            )
                    else:
                        epoch_data['features'][key].append(value.detach().cpu())

            for i, length in enumerate(sequence_lengths):
                epoch_data['predictions'].append(predictions[i, :length].detach().cpu())

            epoch_data['video_names'].extend(batch[4])
            epoch_data['labels'].append(batch_features['labels'].detach().cpu())

            for i, length in enumerate(sequence_lengths):
                epoch_data['frame_labels'].append(
                    batch_features['frame_level_labels'][i, :length].detach().cpu()
                )

            if intermediate_features is not None:
                for key, value in intermediate_features.items():
                    if isinstance(value, torch.Tensor):
                        epoch_data['model_outputs'][key].append(value.detach().cpu())
                    elif isinstance(value, dict):
                        for sub_key, sub_value in value.items():
                            full_key = f"{key}_{sub_key}"
                            epoch_data['model_outputs'][full_key].append(sub_value.detach().cpu())

            pbar.set_postfix({'loss': f"{losses.avg:.4f}", 'batch_loss': f"{loss.item():.4f}"})

        metrics = self.val_metric_calculator.evaluate_epoch()

        all_predictions = torch.cat([pred.view(-1) for pred in epoch_data['predictions']], dim=0)

        self.setup.visualizer.plot_prediction_distribution(
            predictions=all_predictions,
            step=epoch,
            mode='val'
        )

        self.prediction_visualizer.visualize_predictions(
            predictions=epoch_data['predictions'],
            labels=epoch_data['labels'],
            frame_labels=epoch_data['frame_labels'],
            video_names=epoch_data['video_names'],
            epoch=epoch,
            is_final_best=self.checkpoint_manager.is_best_flag
        )

        if self.save_viz_data:
            self.save_features_for_visualization(
                features=epoch_data['features'],
                video_names=epoch_data['video_names'],
                epoch=epoch,
                split='val',
                predictions=epoch_data['predictions'],
                labels=torch.cat(epoch_data['labels'], dim=0),
                frame_labels=epoch_data['frame_labels'],
                model_outputs=epoch_data['model_outputs'],
                sequence_lengths=epoch_data['sequence_lengths']
            )

        return metrics

    def _should_save_features(self, epoch: int) -> bool:
        if not self.save_viz_data:
            return False

        is_first_epoch = epoch == 0
        is_last_epoch = epoch == self.config.training.max_epochs - 1
        is_save_interval = epoch % self.config.visualization.save_interval == 0
        is_best_epoch = self.checkpoint_manager.is_best_epoch()

        return is_first_epoch or is_last_epoch or is_save_interval or is_best_epoch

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
    ):
        should_save = False

        if self.checkpoint_manager.is_best_flag:
            print(f"checkpoint_manager.is_best_flag(): 验证集上性能最好的epoch，也保存")
            should_save = True

            viz_data_dir = os.path.join(self.config.work_dir.base, 'viz_data')
            best_epoch_file = os.path.join(viz_data_dir, 'best_epoch.txt')
            if os.path.exists(best_epoch_file):
                with open(best_epoch_file, 'r') as f:
                    old_best_epoch = int(f.read().strip())
                    old_best_dir = os.path.join(viz_data_dir, f'epoch_{old_best_epoch}')
                    if os.path.exists(old_best_dir):
                        shutil.rmtree(old_best_dir)

            os.makedirs(viz_data_dir, exist_ok=True)
            with open(best_epoch_file, 'w') as f:
                f.write(str(epoch))

        if epoch == self.config.training.max_epochs - 1:
            print(f"epoch == self.config.training.max_epochs - 1: 最后一个epoch，也保存")
            should_save = True

        if epoch % self.config.visualization.save_interval == 0:
            print(f"epoch % self.config.visualization.save_interval == 0: 指定保存的epoch，也保存")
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
                        print(f"Warning: Failed to concatenate model outputs for {key}")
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
        print(f"Features saved to {save_path}")

    def _prepare_batch_features(self, batch) -> Dict[str, torch.Tensor]:
        if self.is_fusion_model:
            return {
                'fused_features': batch[0].to(self.device),
                'video_features': batch[5].to(self.device),
                'audio_features': batch[6].to(self.device),
                'text_features': batch[7].to(self.device),
                'masks': batch[1].to(self.device),
                'labels': batch[2].to(self.device),
                'frame_level_labels': batch[3].to(self.device)
            }
        else:
            return {
                'features': batch[0].to(self.device),
                'masks': batch[1].to(self.device),
                'labels': batch[2].to(self.device),
                'frame_level_labels': batch[3].to(self.device)
            }

    def _forward_pass(self, batch_features: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        if self.is_fusion_model:
            outputs = self.model(
                video=batch_features['video_features'],
                audio=batch_features['audio_features'],
                text=batch_features['text_features'],
                mask=batch_features['masks']
            )
        else:
            outputs = self.model(
                batch_features['features'],
                batch_features['masks']
            )

        if isinstance(outputs, tuple):
            predictions, intermediate_features = outputs
            return predictions, intermediate_features
        else:
            return outputs, None

    def _compute_loss(self, predictions: torch.Tensor, batch_features: Dict[str, torch.Tensor], mode: str = 'train') -> torch.Tensor:
        if self.config.loss.type == 'frame_level_fully_supervised':
            return self.loss_fn(
                predictions,
                batch_features['frame_level_labels'],
                batch_features['masks']
            )
        elif self.config.loss.type in ['mil', 'mil_temporal_smooth']:
            loss = self.loss_fn(
                predictions,
                batch_features['labels'],
                batch_features['masks']
            )

            if self.config.loss.type == 'mil_temporal_smooth' and isinstance(loss, tuple):
                total_loss, mil_loss, smooth_loss = loss

                prefix = f'{mode}/'
                self.setup.writer.add_scalar(f'{prefix}loss/mil', mil_loss.item(), self.current_step)
                self.setup.writer.add_scalar(f'{prefix}loss/smooth', smooth_loss.item(), self.current_step)
                return total_loss

            return loss
        else:
            raise ValueError(f"Unsupported loss type: {self.config.loss.type}")

    def _get_loss_function(self, loss_config):
        if loss_config.type == 'mil':
            return MILLoss(
                pooling_method=loss_config.pooling_method,
                k_adaptive=loss_config.k_adaptive
            )
        elif loss_config.type == 'frame_level_fully_supervised':
            return FrameLevelLoss()
        elif loss_config.type == 'mil_temporal_smooth':
            return MILTemporalSmoothLoss(
                pooling_method=loss_config.pooling_method,
                k_adaptive=loss_config.k_adaptive,
                smooth_type=loss_config.smooth_type,
                temporal_smooth_weight=loss_config.temporal_smooth_weight,
                writer=self.setup.writer
            )
        else:
            raise ValueError(f"Unsupported loss type: {loss_config.type}")

    def _get_optimizer(self, config):
        optimizer_type = config.training.optimizer.type.lower()
        optimizer_params = {
            'params': self.model.parameters(),
            'lr': config.training.optimizer.lr,
            'weight_decay': config.training.optimizer.weight_decay
        }

        if optimizer_type == 'adam':
            return torch.optim.Adam(**optimizer_params)
        elif optimizer_type == 'adamw':
            return torch.optim.AdamW(**optimizer_params)
        elif optimizer_type == 'sgd':
            optimizer_params.update({
                'momentum': config.training.optimizer.get('momentum', 0.9),
                'weight_decay': config.training.optimizer.get('weight_decay', 0)
            })
            return torch.optim.SGD(**optimizer_params)
        else:
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}")

    def _get_scheduler(self, config):
        if not hasattr(config.training, 'scheduler') or not config.training.scheduler.type:
            return None

        scheduler_config = config.training.scheduler
        scheduler_type = scheduler_config.type.lower()

        if scheduler_type == 'step':
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config.step_size,
                gamma=scheduler_config.gamma
            )
        elif scheduler_type in ['cosine', 'cosineannealinglr']:
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config.training.max_epochs,
                eta_min=scheduler_config.eta_min if hasattr(scheduler_config, 'eta_min') else 0
            )
        elif scheduler_type == 'cosineannealingwarmrestarts':
            return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=scheduler_config.T_0,
                T_mult=scheduler_config.T_mult if hasattr(scheduler_config, 'T_mult') else 1,
                eta_min=scheduler_config.eta_min if hasattr(scheduler_config, 'eta_min') else 0
            )
        elif scheduler_type == 'reduce_on_plateau':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=scheduler_config.mode,
                factor=scheduler_config.factor,
                patience=scheduler_config.patience,
                verbose=True
            )
        else:
            raise ValueError(f"Unsupported scheduler type: {scheduler_config.type}")
