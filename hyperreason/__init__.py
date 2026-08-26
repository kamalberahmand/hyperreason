"""HyperReason: evidence-guided hyperbolic reasoning for multi-view clustering."""

from .model import HyperReason, HyperReasonConfig
from .losses import LossConfig, total_loss
from .metrics import evaluate, clustering_accuracy

__version__ = "0.1.0"
__all__ = ["HyperReason", "HyperReasonConfig", "LossConfig", "total_loss",
           "evaluate", "clustering_accuracy"]
