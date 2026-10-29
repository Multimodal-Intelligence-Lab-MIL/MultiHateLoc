from .model_factory import ModelFactory


from .cbranch import CBranch, EnhancedCBranch


from . import basic_fusion_models
from . import fusion_models
from . import attentional_fusion_models


ModelFactory.register('cbranch')(CBranch)
ModelFactory.register('enhanced_cbranch')(EnhancedCBranch)


__all__ = ['ModelFactory', 'CBranch', 'EnhancedCBranch']
