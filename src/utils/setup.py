import os
import logging
from pathlib import Path
from typing import Dict, Any
from matplotlib.colors import LightSource
import torch
from torch.utils.tensorboard import SummaryWriter
import wandb
from src.utils.visualisation import TrainingVisualizer
import sys

class ExperimentSetup:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.setup_work_dir()
        self.setup_logging()
        self.setup_tracking()

        self.best_metrics = {
            'train': {},
            'val': {}
        }

    def setup_work_dir(self):
        base_dir = Path(self.config.work_dir.base)

        dirs = {
            'log': base_dir / 'logs',
            'checkpoint': base_dir / 'checkpoints',
            'tensorboard': base_dir / 'tensorboard',
            'predictions': base_dir / 'predictions',
            'attention': base_dir / 'attention_weights',
            'viz': base_dir / 'visualizations'
        }

        for dir_path in dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)

        self.dirs = dirs

    def setup_logging(self):
        log_format = '%(asctime)s - %(levelname)s - %(message)s'

        self.logger = logging.getLogger()
        self.logger.setLevel(getattr(logging, self.config.logging.log_level))

        self.logger.handlers.clear()

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(log_format))
        self.logger.addHandler(console_handler)

        log_file = self.dirs['log'] / 'train.log'
        if log_file.exists():
            self.logger.warning(f"日志文件 {log_file} 已存在，删除后重新创建")
            log_file.unlink()

        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setFormatter(logging.Formatter(log_format))
        self.logger.addHandler(file_handler)

        self.logger.info("=" * 50)
        self.logger.info("开始新的训练会话")
        self.logger.info("=" * 50)

        self.logger.info(f"实验名称: {self.config.experiment.name}")
        self.logger.info(f"工作目录: {self.config.work_dir.base}")
        self.logger.info(f"模态: {self.config.model.modality}")

        self.logger.info("\n模型配置:")
        self.logger.info(f"- 模态: {self.config.model.modality}")
        self.logger.info(f"- 隐藏层维度: {self.config.model.hidden_dim}")
        self.logger.info(f"- Dropout率: {self.config.model.dropout}")

        self.logger.info("\n损失函数配置:")
        self.logger.info(f"- 损失函数: {self.config.loss.type}")

        self.logger.info("\n训练配置:")
        self.logger.info(f"- 批次大小: {self.config.training.batch_size}")
        self.logger.info(f"- 最大轮次: {self.config.training.max_epochs}")
        self.logger.info(f"- 学习率: {self.config.training.optimizer.lr}")
        self.logger.info(f"- Weight Decay: {self.config.training.optimizer.weight_decay}")
        self.logger.info(f"- 优化器: {self.config.training.optimizer.type}")
        self.logger.info(f"- 学习率learning_rate{self.config.training.optimizer.lr}")
        self.logger.info(f"- 学习率调度器: {self.config.training.scheduler.type}")
        self.logger.info(f"- 设备: {self.config.training.device}")

        self.logger.info("\n检查点配置:")
        self.logger.info(f"- 监控指标: {self.config.checkpointing.monitor}")
        self.logger.info(f"- 模式: {self.config.checkpointing.mode}")

        self.logger.info("\n数据集配置:")
        self.logger.info(f"- 特征目录: {self.config.dataset.modalities[self.config.model.modality].dir}")

        self.logger.info("=" * 50)

    def setup_tracking(self):
        if self.config.logging.tensorboard.enabled:
            self.writer = SummaryWriter(
                self.dirs['tensorboard'],
                flush_secs=self.config.logging.tensorboard.flush_secs
            )
            self.visualizer = TrainingVisualizer(self.config, self.writer)

    def log_model_graph(self, model, example_input):
        if hasattr(self, 'writer'):
            try:
                self.writer.add_graph(model, example_input)
                if isinstance(example_input, tuple):
                    logging.info("Successfully logged multi-modal model graph")
                else:
                    logging.info("Successfully logged single-modal model graph")
            except Exception as e:
                logging.warning(f"Failed to log model graph: {str(e)}")
                logging.info("Model graph logging skipped - this won't affect training")

    def log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = '') -> None:
        if not metrics:
            return

        metrics_with_prefix = {f"{prefix}{k}": v for k, v in metrics.items()}

        if hasattr(self, 'writer'):
            for name, value in metrics_with_prefix.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(name, value, step)

        log_str = f"\nStep {step} {prefix} metrics:"
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                log_str += f"\n{name}: {value:.4f}"
            else:
                log_str += f"\n{name}: {value}"

        self.logger.info(log_str)

    def log_best_metrics(self, metrics, epoch, prefix=''):
        phase = prefix.rstrip('/')

        for metric_name, metric_value in metrics.items():
            if not isinstance(metric_value, (int, float)):
                continue

            if (metric_name not in self.best_metrics[phase] or
                metric_value > self.best_metrics[phase].get(metric_name, {}).get('value', float('-inf'))):
                self.best_metrics[phase][metric_name] = {
                    'value': metric_value,
                    'epoch': epoch
                }

                if hasattr(self, 'writer'):
                    self.writer.add_scalar(
                        f'{prefix}best_{metric_name}',
                        metric_value,
                        global_step=epoch
                    )

                log_str = (f"New Best {prefix}{metric_name} at Epoch {epoch}: "
                        f"{metric_value:.4f}")
                self.logger.info(log_str)

        return self.best_metrics[phase]

    def cleanup(self):
        if hasattr(self, 'writer'):
            self.writer.close()
        if self.visualizer:
            self.visualizer.cleanup()
        if self.config.logging.wandb.enabled:
            wandb.finish()
