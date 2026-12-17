"""
Inference Module untuk real-time prediction
"""

from .ai_server import (
    TelemetryPredictor,
    create_app,
    predict_telemetry
)

from .test_ai import (
    test_prediction,
    benchmark_model,
    validate_predictions
)

from .ai_server import TelemetryPredictor

__all__ = [
    'TelemetryPredictor',
    'create_app',
    'predict_telemetry',
    'test_prediction',
    'benchmark_model',
    'validate_predictions'
]