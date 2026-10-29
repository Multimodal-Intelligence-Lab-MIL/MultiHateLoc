from typing import Dict, Any
import torch
from pathlib import Path
from src.utils.setup import ExperimentSetup
from src.utils.checkpointing import CheckpointManager

class BaseTrainer:
    def __init__(self, model: torch.nn.Module, config: Dict[str, Any]):
        self.model = model
        self.config = config

        self.setup = ExperimentSetup(config)
        self.logger = self.setup.logger
        self.writer = getattr(self.setup, 'writer', None)

        self.checkpoint_manager = CheckpointManager(
            config,
            self.setup.dirs['checkpoint']
        )

    def save_predictions(self, outputs: Dict[str, torch.Tensor], names: list):
        if self.config['evaluation']['inference']['save']['predictions']:
            for pred, name in zip(outputs['predictions'], names):
                save_path = self.setup.dirs['predictions'] / f'{name}_pred.npy'
                torch.save(pred.cpu(), save_path)

    def save_attention(self, outputs: Dict[str, torch.Tensor], names: list):
        if self.config['evaluation']['inference']['save']['attention_weights']:
            for attn, name in zip(outputs['attention_weights'], names):
                save_path = self.setup.dirs['attention'] / f'{name}_attn.npy'
                torch.save(attn.cpu(), save_path)

    def log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = ''):
        for name, value in metrics.items():
            self.logger.info(f'{prefix}{name}: {value:.4f}')

        if self.writer is not None:
            for name, value in metrics.items():
                self.writer.add_scalar(f'{prefix}{name}', value, step)

        if self.config['logging']['wandb']['enabled']:
            import wandb
            wandb.log(metrics, step=step)
