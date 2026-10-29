import os
from pathlib import Path
import torch
from typing import Dict, Any

class CheckpointManager:
    def __init__(self, save_dir: str, metric_name: str = 'loss', mode: str = 'min', max_keep: int = 3):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.metric_name = metric_name
        self.mode = mode
        self.max_keep = max_keep

        self.best_metric = float('inf') if mode == 'min' else float('-inf')
        self.checkpoints = []
        self._is_best_flag = False

    @property
    def is_best_flag(self):
        return self._is_best_flag

    def is_best(self, metric_value: float) -> bool:
        if self.mode == 'min':
            self._is_best_flag = metric_value < self.best_metric
            return self._is_best_flag
        else:
            self._is_best_flag = metric_value > self.best_metric
            return self._is_best_flag

    def save_checkpoint(self, state: Dict[str, Any], is_best: bool, epoch: int):
        self.save_dir.mkdir(parents=True, exist_ok=True)

        try:
            latest_path = self.save_dir / f'epoch_{epoch}.pth'

            tmp_path = latest_path.with_suffix('.tmp')
            torch.save(state, tmp_path)

            tmp_path.rename(latest_path)
            self.checkpoints.append(latest_path)

            if is_best:
                for old_best_path in self.save_dir.glob('best-epoch=*.pth'):
                    try:
                        old_best_path.unlink()
                    except OSError:
                        print(f"Warning: Failed to delete old best model: {old_best_path}")

                metric_value = state['metrics'][self.metric_name]
                best_path = self.save_dir / f'best-epoch={epoch:d}-{self.metric_name}={metric_value:.3f}.pth'

                tmp_best_path = best_path.with_suffix('.tmp')
                torch.save(state, tmp_best_path)
                tmp_best_path.rename(best_path)
                self.best_metric = metric_value

            if len(self.checkpoints) > self.max_keep:
                old_ckpt = self.checkpoints.pop(0)
                if old_ckpt.exists():
                    try:
                        old_ckpt.unlink()
                    except OSError:
                        print(f"Warning: Failed to delete old checkpoint: {old_ckpt}")

        except Exception as e:
            print(f"Error saving checkpoint: {str(e)}")

            if 'tmp_path' in locals() and tmp_path.exists():
                tmp_path.unlink()
            if 'tmp_best_path' in locals() and tmp_best_path.exists():
                tmp_best_path.unlink()
            raise

    def load_checkpoint(self, path: str) -> Dict[str, Any]:
        return torch.load(path)
