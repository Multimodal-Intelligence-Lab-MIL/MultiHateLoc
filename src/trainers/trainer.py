import torch
from torch.utils.data import DataLoader
from src.utils.metrics import MetricCalculator_WeaklySupervised, AverageMeter
from src.utils.checkpointing import CheckpointManager
from src.utils.setup import ExperimentSetup
from tqdm import tqdm
import numpy as np

from src.loss import MILLoss, FrameLevelLoss, MILTemporalSmoothLoss


class Trainer:
    def __init__(self, model, config):
        self.model = model
        self.config = config

        self.setup = ExperimentSetup(config)

        self.device = torch.device(config.training.device)
        self.model = self.model.to(self.device)

        self.is_fusion_model = config.model.type in ["early_fusion", "late_fusion", "temporal_fusion", "self_attention", "transformer", "simple_fusion"]

        self.optimizer = self._get_optimizer(config)

        self.loss_fn  = self._get_loss_function(config.loss)

        self.scheduler = self._get_scheduler(config)

        self.checkpoint_manager = CheckpointManager(
            save_dir=config.work_dir.train.checkpoint_dir,
            metric_name=config.checkpointing.monitor,
            mode=config.checkpointing.mode,
            max_keep=config.checkpointing.save_top_k
        )

        self.train_metric_calculator = MetricCalculator_WeaklySupervised(config=config)
        self.val_metric_calculator = MetricCalculator_WeaklySupervised(config=config)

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
                temporal_smooth_weight=loss_config.temporal_smooth_weight
            )
        else:
            raise ValueError(f"Unsupported loss type: {loss_config.type}")

    def _get_optimizer(self, config):
        optimizer_type = config.training.optimizer.type
        optimizer_params = {
            'params': self.model.parameters(),
            'lr': config.training.optimizer.lr
        }

        if optimizer_type == 'Adam':
            return torch.optim.Adam(**optimizer_params)
        elif optimizer_type == 'AdamW':
            return torch.optim.AdamW(**optimizer_params)
        elif optimizer_type == 'SGD':
            optimizer_params.update({
                'momentum': config.training.optimizer.get('momentum', 0.9),
                'weight_decay': config.training.optimizer.get('weight_decay', 0)
            })
            return torch.optim.SGD(**optimizer_params)
        else:
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}")

    def _get_scheduler(self, config):
        scheduler_config = config.training.scheduler
        if not hasattr(scheduler_config, 'type'):
            return None

        if scheduler_config.type == 'MultiStepLR':
            return torch.optim.lr_scheduler.MultiStepLR(
            self.optimizer,
            milestones=scheduler_config.milestones,
            gamma=scheduler_config.rate
        )
        elif scheduler_config.type == 'CosineAnnealingLR':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=scheduler_config.T_max,
                eta_min=scheduler_config.eta_min
            )
        elif scheduler_config.type == 'CosineAnnealingWarmRestarts':
            return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=scheduler_config.T_0,
                T_mult=scheduler_config.T_mult,
                eta_min=scheduler_config.eta_min
            )
        else:
            raise ValueError(f"Unsupported scheduler type: {scheduler_config.type}")

    def train_epoch(self, train_loader, epoch: int):
        self.model.train()
        losses = AverageMeter()
        losses.reset()

        self.train_metric_calculator.reset()

        pbar = tqdm(train_loader, desc='Training')
        for batch_idx, batch in enumerate(pbar):
            if self.config.model.type in ["simple_fusion", "early_fusion", "late_fusion", "temporal_fusion", "self_attention", "transformer"]:
                video_features = batch[5].to(self.device)
                audio_features = batch[6].to(self.device)
                text_features = batch[7].to(self.device)
                masks = batch[1].to(self.device)
                labels = batch[2].to(self.device)
                frame_level_labels = batch[3].to(self.device)
                video_name = batch[4]

                predictions = self.model(video_features, audio_features, text_features, masks)

            elif self.config.model.modality == 'multi_modal':
                fused_features, masks, labels, frame_level_labels, video_name,\
                    video_features, audio_features, text_features = (
                            batch[0].to(self.device),
                            batch[1].to(self.device),
                            batch[2].to(self.device),
                            batch[3].to(self.device),
                            batch[4],
                            batch[5].to(self.device),
                            batch[6].to(self.device),
                            batch[7].to(self.device)
                        )

                features = fused_features
                predictions = self.model(fused_features)

            elif self.config.model.modality in ['video', 'audio', 'text']:
                features, masks, labels, frame_level_labels, video_name = (
                    batch[0].to(self.device),
                    batch[1].to(self.device),
                    batch[2].to(self.device),
                    batch[3].to(self.device),
                    batch[4]
                )

                predictions = self.model(features)

            else:
                raise ValueError(f"Unsupported modality: {self.config.model.modality}")

            if self.config.loss.type == 'frame_level_fully_supervised':
                loss = self.loss_fn(predictions, frame_level_labels, masks)
                print(f"Predictions shape: {predictions.shape}, Labels shape: {frame_level_labels.shape}")

            elif self.config.loss.type == 'mil':
                loss = self.loss_fn(predictions, labels, masks)
                print(f"Predictions shape: {predictions.shape}, Labels shape: {labels.shape}")

            elif self.config.loss.type == 'mil_temporal_smooth':
                loss = self.loss_fn(predictions, labels, masks)
                print(f"Predictions shape: {predictions.shape}, Labels shape: {labels.shape}")

            else:
                raise ValueError(f"Unsupported loss type: {self.config.loss.type}")

            if self.config.model.type in ["simple_fusion", "early_fusion", "late_fusion", "temporal_fusion", "self_attention", "transformer"]:
                batch_size = video_features.size(0)
            else:
                batch_size = features.size(0)

            losses.update(loss.item(), batch_size)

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
                    video_labels=labels,
                    frame_labels=frame_level_labels,
                    masks=masks,
                    video_names=video_name
            )

            pbar.set_postfix({'loss': loss.item()})

            global_step = epoch * len(train_loader) + batch_idx + 1

            self.setup.visualizer.log_loss_lr(
                loss=loss.item(),
                lr=self.optimizer.param_groups[0]['lr'],
                step=global_step,
                mode='train'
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
        total_loss = 0
        losses = AverageMeter()
        self.val_metric_calculator.reset()

        for batch_idx, batch in enumerate(tqdm(val_loader, desc='Evaluating')):
            if self.config.model.type in ["simple_fusion", "early_fusion", "late_fusion", "temporal_fusion", "self_attention", "transformer"]:
                video_features = batch[5].to(self.device)
                audio_features = batch[6].to(self.device)
                text_features = batch[7].to(self.device)
                masks = batch[1].to(self.device)
                labels = batch[2].to(self.device)
                frame_level_labels = batch[3].to(self.device)
                video_name = batch[4]

                predictions = self.model(video_features, audio_features, text_features, masks)
                batch_size = video_features.size(0)

            elif self.config.model.modality == 'multi_modal':
                fused_features, masks, labels, frame_level_labels, video_name,\
                    video_features, audio_features, text_features = (
                            batch[0].to(self.device),
                            batch[1].to(self.device),
                            batch[2].to(self.device),
                            batch[3].to(self.device),
                            batch[4],
                            batch[5].to(self.device),
                            batch[6].to(self.device),
                            batch[7].to(self.device)
                        )

                predictions = self.model(fused_features)
                batch_size = fused_features.size(0)

            elif self.config.model.modality in ['video', 'audio', 'text']:
                features, masks, labels, frame_level_labels, video_name = (
                    batch[0].to(self.device),
                    batch[1].to(self.device),
                    batch[2].to(self.device),
                    batch[3].to(self.device),
                    batch[4]
                )

                predictions = self.model(features)
                batch_size = features.size(0)

            else:
                raise ValueError(f"Unsupported modality: {self.config.model.modality}")

            if self.config.loss.type == 'frame_level_fully_supervised':
                loss = self.loss_fn(predictions, frame_level_labels, masks)
            elif self.config.loss.type == 'mil':
                loss = self.loss_fn(predictions, labels, masks)
            elif self.config.loss.type == 'mil_temporal_smooth':
                loss = self.loss_fn(predictions, labels, masks)
            else:
                raise ValueError(f"Unsupported loss type: {self.config.loss.type}")

            losses.update(loss.item(), batch_size)

            total_loss += loss.item()

            video_metrics_batch, frame_metrics_batch = self.val_metric_calculator.evaluate_batch(
                    predictions=predictions,
                    video_labels=labels,
                    frame_labels=frame_level_labels,
                    masks=masks,
                    video_names=video_name
            )

            global_step = (epoch - 1) * len(val_loader) + batch_idx + 1
            self.setup.visualizer.log_loss_lr(
                loss=loss.item(),
                lr=self.optimizer.param_groups[0]['lr'],
                step=global_step,
                mode='val'
            )

        video_results = self.val_metric_calculator.video_results
        video_predictions = video_results['predictions']
        video_labels = video_results['labels']
        frame_results = self.val_metric_calculator.frame_results
        frame_predictions = frame_results['predictions']
        frame_labels = frame_results['labels']

        self.setup.visualizer.plot_prediction_distribution(
            predictions=frame_predictions,
            step=epoch,
            mode='val'
        )

        return self.val_metric_calculator.evaluate_epoch()
