"""
Utility functions and classes for the hotel assistant model.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from dataclasses import dataclass
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration class for model loading and inference."""
    
    model_path: str
    torch_dtype: torch.dtype = torch.bfloat16
    device_map: str = "auto"
    trust_remote_code: bool = True
    max_new_tokens: int = 200
    temperature: float = 0.5
    top_p: float = 0.9
    do_sample: bool = True


def load_model_safe(config: ModelConfig) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Safely load the model and tokenizer with error handling.
    
    Args:
        config (ModelConfig): Model configuration
        
    Returns:
        Tuple[AutoModelForCausalLM, AutoTokenizer]: Loaded model and tokenizer
        
    Raises:
        ValueError: If model loading fails
    """
    try:
        logger.info(f"Loading model from {config.model_path}")
        
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_path,
            trust_remote_code=config.trust_remote_code
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            config.model_path,
            torch_dtype=config.torch_dtype,
            device_map=config.device_map,
            trust_remote_code=config.trust_remote_code
        )
        
        logger.info(f"Model loaded successfully on device: {model.device}")
        return model, tokenizer
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise ValueError(f"Model loading failed: {e}")


def check_gpu_availability() -> dict:
    """
    Check GPU availability and memory status.
    
    Returns:
        dict: GPU status information
    """
    gpu_info = {
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_names": []
    }
    
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            memory_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            gpu_info["gpu_names"].append({
                "device": i,
                "name": gpu_name,
                "memory_gb": round(memory_total, 2)
            })
    
    return gpu_info


def format_hotel_response(response: str, hotel_names: list) -> str:
    """
    Format hotel recommendation response for display.
    
    Args:
        response (str): Raw model response
        hotel_names (list): Extracted hotel names
        
    Returns:
        str: Formatted response
    """
    if not hotel_names:
        return f"Response: {response}\n⚠️ No specific hotels recommended"
    
    formatted = f"Response: {response}\n\n"
    formatted += "🏨 Recommended Hotels:\n"
    for i, hotel in enumerate(hotel_names, 1):
        formatted += f"  {i}. {hotel}\n"
    
    return formatted


def estimate_memory_requirements(model_path: str) -> dict:
    """
    Estimate memory requirements for the model.
    
    Args:
        model_path (str): Path to the model
        
    Returns:
        dict: Memory requirement estimates
    """
    try:
        # Try to read config to estimate size
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_path)
        
        # Rough estimation based on model parameters
        # This is a simplified calculation
        vocab_size = getattr(config, 'vocab_size', 50000)
        hidden_size = getattr(config, 'hidden_size', 2048)
        num_layers = getattr(config, 'num_hidden_layers', 24)
        
        # Estimate parameters (very rough)
        embedding_params = vocab_size * hidden_size
        layer_params = num_layers * hidden_size * hidden_size * 4  # Simplified
        total_params = embedding_params + layer_params
        
        # Memory estimation (in GB)
        # bfloat16 = 2 bytes per parameter
        model_memory_gb = (total_params * 2) / (1024**3)
        
        return {
            "estimated_params": total_params,
            "estimated_memory_gb": round(model_memory_gb, 2),
            "recommended_gpu_memory_gb": round(model_memory_gb * 1.5, 2)  # Add overhead
        }
        
    except Exception as e:
        logger.warning(f"Could not estimate memory requirements: {e}")
        return {
            "estimated_params": "Unknown",
            "estimated_memory_gb": "Unknown", 
            "recommended_gpu_memory_gb": 8  # Conservative estimate
        }