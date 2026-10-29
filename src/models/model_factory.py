from typing import Dict, Type
import torch.nn as nn
from functools import wraps

class ModelFactory:
    _models: Dict[str, Type[nn.Module]] = {}

    @classmethod
    def register(cls, name: str = None):
        def decorator(model_class: Type[nn.Module]):
            model_name = name or model_class.__name__.lower()
            if model_name in cls._models:
                print(f"Warning: Model {model_name} is already registered. It will be overwritten.")
            cls._models[model_name] = model_class
            return model_class
        return decorator

    @classmethod
    def get_model(cls, model_type: str, config) -> nn.Module:
        if model_type not in cls._models:
            raise ValueError(
                f"Model type '{model_type}' not found. Available models: {list(cls._models.keys())}"
            )

        model_class = cls._models[model_type]
        return model_class(config)

    @classmethod
    def list_models(cls) -> list:
        return list(cls._models.keys())
