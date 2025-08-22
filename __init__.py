"""
FLUX Edge Inference Optimization Framework

Advanced neural network optimization framework for deploying FLUX.1-schnell 
text-to-image models on edge devices. Implements state-of-the-art pruning 
techniques, attention optimization, and model compression strategies.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .src.pruning import IterativePruner
from .src.evaluation import LPIPSEvaluator, SSIMEvaluator
from .src.hooks import AttentionHook, FeedForwardHook
from .src.utils import ModelUtils

__all__ = [
    "IterativePruner",
    "LPIPSEvaluator", 
    "SSIMEvaluator",
    "AttentionHook",
    "FeedForwardHook",
    "ModelUtils",
]
