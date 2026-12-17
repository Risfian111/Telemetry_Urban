"""
Data module for handling telemetry datasets
"""

from pathlib import Path

__all__ = ['DATA_ROOT', 'get_data_path']

DATA_ROOT = Path(__file__).parent

def get_data_path(filename: str) -> Path:
    """
    Get full path to data file
    
    Args:
        filename: Name of the data file
    
    Returns:
        Path object to the file
    """
    return DATA_ROOT / filename