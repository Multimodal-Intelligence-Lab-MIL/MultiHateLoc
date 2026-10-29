from pathlib import Path
import yaml
from omegaconf import OmegaConf
from typing import Optional, Dict, Any

class Config:
    def __init__(self, base_config_path: str,
                 exp_config: Optional[str] = None,
                 overrides: Optional[Dict[str, Any]] = None
    ):
        self.config = OmegaConf.load(base_config_path)

        if 'experiment' not in self.config:
            self.config.experiment = {
                'name': 'debug_exp',
                'work_dir': 'work_dirs/debug_exp',
                'log_dir': 'work_dirs/debug_exp/logs',
                'checkpoint_dir': 'work_dirs/debug_exp/checkpoints',
                'tensorboard_dir': 'work_dirs/debug_exp/tensorboard',
                'predictions_dir': 'work_dirs/debug_exp/predictions',
                'attention_weights_dir': 'work_dirs/debug_exp/attention_weights',
                'visualization_dir': 'work_dirs/debug_exp/visualization',
                'description': 'debug experiment'
            }

        if exp_config is not None:
            exp_cfg = OmegaConf.load(exp_config)
            self.config = OmegaConf.merge(self.config, exp_cfg)

        if overrides is not None:
            self.config = OmegaConf.merge(self.config, overrides)

        self._create_work_dirs()

    def _create_work_dirs(self):
        dirs = [
            self.config.work_dir.train.log_dir,
            self.config.work_dir.train.checkpoint_dir,
            self.config.work_dir.train.tensorboard_dir,
            self.config.work_dir.inference.predictions_dir,
            self.config.work_dir.inference.attention_weights_dir,
            self.config.work_dir.inference.visualization_dir,
        ]

        for d in dirs:
            Path(d).mkdir(parents=True, exist_ok=True)

    def __getattr__(self, name):
        try:
            return self.config.get(name)
        except Exception:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def get(self, key: str, default: Any = None) -> Any:
        return OmegaConf.select(self.config, key, default=default)

    def set(self, key: str, value: Any):
        OmegaConf.update(self.config, key, value)
