"""
Saved models module
"""

from pathlib import Path

__all__ = ['MODELS_ROOT', 'get_model_path']

MODELS_ROOT = Path(__file__).parent

def get_model_path(model_name: str = "otak_telemetri_pinn.pth") -> Path:
    """
    Get full path to model file
    
    Args:
        model_name: Name of the model file
    
    Returns:
        Path object to the model
    """
    return MODELS_ROOT / "saved" / model_name