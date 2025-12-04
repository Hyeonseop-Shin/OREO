
from .MyModel.MyModel import MyModel

# OREO models
try:
    from .OREO import OREOConfig, PolicyModel, ValueModel
    OREO_AVAILABLE = True
except ImportError:
    OREO_AVAILABLE = False
    OREOConfig = None
    PolicyModel = None
    ValueModel = None


__all__ = [
    "MyModel",
    "OREOConfig",
    "PolicyModel",
    "ValueModel",
]