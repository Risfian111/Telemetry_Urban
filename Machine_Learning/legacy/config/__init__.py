"""
Configuration module for loading settings
"""

import yaml
from pathlib import Path
from typing import Dict, Any

__all__ = ['load_config', 'get_config_value']

_config_cache = None

def load_config(config_path: str = "config/settings.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config file
    
    Returns:
        Dictionary containing configuration
    """
    global _config_cache
    
    if _config_cache is not None:
        return _config_cache
    
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_file, 'r') as f:
        _config_cache = yaml.safe_load(f)
    
    return _config_cache

def get_config_value(key_path: str, default=None):
    """
    Get nested config value using dot notation
    
    Args:
        key_path: e.g., "pinn.training.epochs"
        default: Default value if key not found
    
    Returns:
        Config value
    """
    config = load_config()
    keys = key_path.split('.')
    
    value = config
    for key in keys:
        if isinstance(value, dict):
            value = value.get(key, default)
        else:
            return default
    
    return value