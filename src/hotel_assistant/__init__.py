"""
Hotel Assistant Model - A fine-tuned language model for hotel recommendation and booking assistance.

This package provides tools for testing and using a fine-tuned Qwen3 model specifically 
trained for hotel recommendation tasks.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .tester import HotelAssistantTester
from .utils import ModelConfig, load_model_safe

__all__ = [
    "HotelAssistantTester",
    "ModelConfig", 
    "load_model_safe"
]