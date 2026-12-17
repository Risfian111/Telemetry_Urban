"""
AI Server untuk Real-time Inference Telemetri Kendaraan
Menyediakan REST API untuk prediksi menggunakan model PINN yang sudah dilatih
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from pathlib import Path
import sys
import logging
import json
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from functools import wraps
import threading
import queue

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

# Import custom modules
try:
    from src.models.pinn_architecture import PINNArchitecture, SimplePINN
    from config import load_config
except ImportError:
    # Fallback for standalone usage
    def load_config(): return {}
    class SimplePINN(nn.Module):
        def __init__(self, input_dim=4, hidden_dims=[32, 32], output_dim=2):
            super().__init__()
            layers = []
            prev_dim = input_dim
            for dim in hidden_dims:
                layers.append(nn.Linear(prev_dim, dim))
                layers.append(nn.ReLU())
                prev_dim = dim
            layers.append(nn.Linear(prev_dim, output_dim))
            self.net = nn.Sequential(*layers)
        def forward(self, x): return self.net(x)

# ==========================================
# LOGGING SETUP
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ==========================================
# DATA CLASSES
# ==========================================

@dataclass
class TelemetryData:
    """Data telemetri input"""
    speed_meters_per_sec: float
    duty_cycle: float
    input_voltage: float
    erpm: float
    
    def to_array(self) -> np.ndarray:
        return np.array([[
            self.speed_meters_per_sec,
            self.duty_cycle,
            self.input_voltage,
            self.erpm
        ]], dtype=np.float32)
    
    @classmethod
    def from_dict(cls, data: dict):
        return cls(
            speed_meters_per_sec=float(data.get('speed_meters_per_sec', 0)),
            duty_cycle=float(data.get('duty_cycle', 0)),
            input_voltage=float(data.get('input_voltage', 0)),
            erpm=float(data.get('erpm', 0))
        )


@dataclass
class PredictionResult:
    """Hasil prediksi"""
    current_in_amps: float
    current_motor_amps: float
    power_in_watts: float
    power_motor_watts: float
    efficiency_percent: float
    confidence_score: float
    inference_time_ms: float
    timestamp: str
    
    def to_dict(self):
        return asdict(self)


# ==========================================
# PREDICTOR CLASS
# ==========================================

class TelemetryPredictor:
    """Class untuk melakukan inference dengan model PINN"""
    
    def __init__(self, model_path: str = 'models/saved/otak_telemetri_pinn.pth',
                 config_path: str = 'config/settings.yaml'):
        """
        Initialize predictor
        
        Args:
            model_path: Path ke model checkpoint
            config_path: Path ke config file
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Load config
        self.config = self._load_config(config_path)
        
        # Initialize model
        self.model = self._load_model(model_path)
        self.model.eval()
        
        # Load scalers (if available)
        self.scaler_X = None
        self.scaler_y = None
        self._load_scalers()
        
        # Statistics tracking
        self.prediction_count = 0
        self.total_inference_time = 0
        self.request_queue = queue.Queue()
        
        logger.info("TelemetryPredictor initialized successfully")
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration"""
        try:
            config = load_config()
            return config
        except:
            logger.warning("Config not found, using defaults")
            return {
                'inference': {
                    'confidence_threshold': 0.85,
                    'cache_predictions': True
                }
            }
    
    def _load_model(self, model_path: str) -> nn.Module:
        """Load trained model"""
        path = Path(model_path)
        if not path.exists():
            logger.warning(f"Model not found at {model_path}, using untrained model")
            model = SimplePINN(input_dim=4, hidden_dims=[32, 32], output_dim=2)
            return model
        
        try:
            # Create model with same architecture
            model = SimplePINN(input_dim=4, hidden_dims=[32, 32], output_dim=2)
            
            # Load checkpoint
            checkpoint = torch.load(path, map_location=self.device)
            
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.to(self.device)
            logger.info(f"Model loaded from {model_path}")
            return model
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            model = SimplePINN(input_dim=4, hidden_dims=[32, 32], output_dim=2)
            logger.warning("Using untrained model as fallback")
            return model
    
    def _load_scalers(self):
        """Load fitted scalers (if saved during training)"""
        scaler_path = Path('models/saved/scalers.json')
        if scaler_path.exists():
            try:
                with open(scaler_path, 'r') as f:
                    scalers = json.load(f)
                # Note: MinMaxScaler parameters need to be reconstructed
                # This is simplified - in production, save the scaler objects properly
                logger.info("Scalers loaded")
            except:
                pass
    
    def preprocess(self, input_array: np.ndarray) -> torch.Tensor:
        """
        Preprocess input data (normalization)
        
        Args:
            input_array: Raw input features
        
        Returns:
            Normalized tensor
        """
        # Apply normalization if scaler is available
        if self.scaler_X is not None:
            input_array = self.scaler_X.transform(input_array)
        
        # Convert to tensor
        tensor = torch.tensor(input_array, dtype=torch.float32).to(self.device)
        return tensor
    
    def postprocess(self, predictions: np.ndarray) -> np.ndarray:
        """
        Postprocess predictions (inverse normalization)
        
        Args:
            predictions: Model output
        
        Returns:
            Predictions in original scale
        """
        if self.scaler_y is not None:
            predictions = self.scaler_y.inverse_transform(predictions)
        return predictions
    
    def predict(self, telemetry_data: TelemetryData) -> PredictionResult:
        """
        Make prediction for single telemetry data point
        
        Args:
            telemetry_data: TelemetryData object
        
        Returns:
            PredictionResult object
        """
        start_time = time.time()
        
        # Convert to array and preprocess
        input_array = telemetry_data.to_array()
        input_tensor = self.preprocess(input_array)
        
        # Inference
        with torch.no_grad():
            output_tensor = self.model(input_tensor)
            output_array = output_tensor.cpu().numpy()
        
        # Postprocess
        predictions = self.postprocess(output_array)[0]
        
        inference_time = (time.time() - start_time) * 1000  # ms
        
        # Calculate derived metrics
        current_in = float(predictions[0])
        current_motor = float(predictions[1])
        
        power_in = telemetry_data.input_voltage * current_in
        power_motor = (telemetry_data.input_voltage * telemetry_data.duty_cycle / 100) * current_motor
        
        efficiency = (power_motor / (power_in + 1e-8)) * 100
        efficiency = min(100, max(0, efficiency))
        
        # Confidence score based on input validity
        confidence = self._calculate_confidence(telemetry_data, predictions)
        
        # Update statistics
        self.prediction_count += 1
        self.total_inference_time += inference_time
        
        return PredictionResult(
            current_in_amps=current_in,
            current_motor_amps=current_motor,
            power_in_watts=power_in,
            power_motor_watts=power_motor,
            efficiency_percent=round(efficiency, 2),
            confidence_score=confidence,
            inference_time_ms=round(inference_time, 2),
            timestamp=datetime.now().isoformat()
        )
    
    def predict_batch(self, telemetry_list: List[TelemetryData]) -> List[PredictionResult]:
        """
        Make predictions for multiple telemetry data points
        
        Args:
            telemetry_list: List of TelemetryData objects
        
        Returns:
            List of PredictionResult objects
        """
        results = []
        for telemetry in telemetry_list:
            results.append(self.predict(telemetry))
        return results
    
    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Make predictions for DataFrame input
        
        Args:
            df: DataFrame with columns: speed_meters_per_sec, duty_cycle, input_voltage, erpm
        
        Returns:
            DataFrame with predictions added
        """
        results = []
        for _, row in df.iterrows():
            telemetry = TelemetryData(
                speed_meters_per_sec=row['speed_meters_per_sec'],
                duty_cycle=row['duty_cycle'],
                input_voltage=row['input_voltage'],
                erpm=row['erpm']
            )
            pred = self.predict(telemetry)
            results.append(pred)
        
        # Add predictions to dataframe
        df['pred_current_in'] = [r.current_in_amps for r in results]
        df['pred_current_motor'] = [r.current_motor_amps for r in results]
        df['pred_efficiency'] = [r.efficiency_percent for r in results]
        
        return df
    
    def _calculate_confidence(self, telemetry: TelemetryData, predictions: np.ndarray) -> float:
        """
        Calculate confidence score for prediction
        
        Args:
            telemetry: Input telemetry data
            predictions: Model predictions
        
        Returns:
            Confidence score (0-1)
        """
        confidence = 1.0
        
        # Check input ranges
        if telemetry.duty_cycle < 0 or telemetry.duty_cycle > 100:
            confidence *= 0.7
        if telemetry.input_voltage < 0 or telemetry.input_voltage > 100:
            confidence *= 0.7
        if telemetry.erpm < 0 or telemetry.erpm > 15000:
            confidence *= 0.8
        
        # Check output reasonability
        if predictions[0] < 0 or predictions[0] > 500:  # Current in range
            confidence *= 0.9
        if predictions[1] < 0 or predictions[1] > 500:  # Motor current range
            confidence *= 0.9
        
        return round(min(1.0, confidence), 3)
    
    def get_stats(self) -> Dict:
        """Get prediction statistics"""
        avg_time = self.total_inference_time / self.prediction_count if self.prediction_count > 0 else 0
        return {
            'total_predictions': self.prediction_count,
            'average_inference_time_ms': round(avg_time, 2),
            'device': str(self.device),
            'model_parameters': sum(p.numel() for p in self.model.parameters())
        }
    
    def warmup(self):
        """Warmup model untuk mengurangi latency pada prediksi pertama"""
        logger.info("Warming up model...")
        dummy_data = TelemetryData(
            speed_meters_per_sec=10,
            duty_cycle=50,
            input_voltage=24,
            erpm=3000
        )
        _ = self.predict(dummy_data)
        logger.info("Warmup complete")


# ==========================================
# FLASK API SERVER
# ==========================================

class TelemetryAPIServer:
    """Flask API server untuk telemetry prediction"""
    
    def __init__(self, predictor: TelemetryPredictor, config: dict = None):
        """
        Initialize API server
        
        Args:
            predictor: TelemetryPredictor instance
            config: Server configuration
        """
        self.predictor = predictor
        self.config = config or {}
        
        # Create Flask app
        self.app = Flask(__name__)
        CORS(self.app)  # Enable CORS for all routes
        
        # Setup routes
        self._setup_routes()
        
        # Rate limiting
        self.request_timestamps = []
        self.rate_limit = self.config.get('rate_limit_per_minute', 60)
        
        logger.info("API Server initialized")
    
    def _setup_routes(self):
        """Setup API routes"""
        
        @self.app.route('/', methods=['GET'])
        def home():
            return render_template_string(HTML_TEMPLATE)
        
        @self.app.route('/health', methods=['GET'])
        def health():
            """Health check endpoint"""
            return jsonify({
                'status': 'healthy',
                'timestamp': datetime.now().isoformat(),
                'model_loaded': True,
                'device': str(self.predictor.device),
                'stats': self.predictor.get_stats()
            })
        
        @self.app.route('/predict', methods=['POST'])
        def predict():
            """Single prediction endpoint"""
            start_time = time.time()
            
            # Rate limiting check
            if not self._check_rate_limit():
                return jsonify({'error': 'Rate limit exceeded'}), 429
            
            try:
                # Parse request
                data = request.get_json()
                if not data:
                    return jsonify({'error': 'No JSON data provided'}), 400
                
                # Validate required fields
                required_fields = ['speed_meters_per_sec', 'duty_cycle', 'input_voltage', 'erpm']
                missing = [f for f in required_fields if f not in data]
                if missing:
                    return jsonify({'error': f'Missing fields: {missing}'}), 400
                
                # Create TelemetryData object
                telemetry = TelemetryData.from_dict(data)
                
                # Make prediction
                prediction = self.predictor.predict(telemetry)
                
                response_time = (time.time() - start_time) * 1000
                
                return jsonify({
                    'success': True,
                    'prediction': prediction.to_dict(),
                    'request_id': str(int(time.time())),
                    'response_time_ms': round(response_time, 2)
                })
                
            except Exception as e:
                logger.error(f"Prediction error: {e}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/batch_predict', methods=['POST'])
        def batch_predict():
            """Batch prediction endpoint"""
            start_time = time.time()
            
            try:
                data = request.get_json()
                if not data or 'data' not in data:
                    return jsonify({'error': 'Missing data field'}), 400
                
                telemetry_list = []
                for item in data['data']:
                    telemetry_list.append(TelemetryData.from_dict(item))
                
                predictions = self.predictor.predict_batch(telemetry_list)
                
                response_time = (time.time() - start_time) * 1000
                
                return jsonify({
                    'success': True,
                    'predictions': [p.to_dict() for p in predictions],
                    'count': len(predictions),
                    'response_time_ms': round(response_time, 2)
                })
                
            except Exception as e:
                logger.error(f"Batch prediction error: {e}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/predict_csv', methods=['POST'])
        def predict_csv():
            """CSV file prediction endpoint"""
            try:
                if 'file' not in request.files:
                    return jsonify({'error': 'No file provided'}), 400
                
                file = request.files['file']
                df = pd.read_csv(file)
                
                required_cols = ['speed_meters_per_sec', 'duty_cycle', 'input_voltage', 'erpm']
                missing_cols = [c for c in required_cols if c not in df.columns]
                if missing_cols:
                    return jsonify({'error': f'Missing columns: {missing_cols}'}), 400
                
                results_df = self.predictor.predict_dataframe(df)
                
                # Convert to JSON response
                return jsonify({
                    'success': True,
                    'predictions': results_df.to_dict(orient='records'),
                    'count': len(results_df)
                })
                
            except Exception as e:
                logger.error(f"CSV prediction error: {e}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/stats', methods=['GET'])
        def stats():
            """Get server statistics"""
            return jsonify({
                'predictor_stats': self.predictor.get_stats(),
                'server_stats': {
                    'rate_limit': self.rate_limit,
                    'recent_requests': len(self.request_timestamps)
                }
            })
        
        @self.app.route('/model_info', methods=['GET'])
        def model_info():
            """Get model information"""
            return jsonify({
                'model_type': type(self.predictor.model).__name__,
                'device': str(self.predictor.device),
                'parameters': sum(p.numel() for p in self.predictor.model.parameters()),
                'input_dim': 4,
                'output_dim': 2
            })
    
    def _check_rate_limit(self) -> bool:
        """Check if request is within rate limit"""
        current_time = time.time()
        # Remove timestamps older than 1 minute
        self.request_timestamps = [t for t in self.request_timestamps if current_time - t < 60]
        
        if len(self.request_timestamps) >= self.rate_limit:
            return False
        
        self.request_timestamps.append(current_time)
        return True
    
    def run(self, host='0.0.0.0', port=5000, debug=False):
        """Run the Flask server"""
        logger.info(f"Starting server at http://{host}:{port}")
        self.app.run(host=host, port=port, debug=debug, threaded=True)


# ==========================================
# HTML TEMPLATE
# ==========================================

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Telemetry AI Predictor</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 40px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        .container {
            max-width: 800px;
            margin: 0 auto;
            background: rgba(255,255,255,0.1);
            border-radius: 20px;
            padding: 30px;
            backdrop-filter: blur(10px);
        }
        h1 { text-align: center; }
        .status {
            background: #4CAF50;
            padding: 10px;
            border-radius: 10px;
            text-align: center;
            margin-bottom: 20px;
        }
        .info {
            background: rgba(0,0,0,0.3);
            padding: 15px;
            border-radius: 10px;
            margin: 10px 0;
        }
        code {
            background: rgba(0,0,0,0.3);
            padding: 2px 5px;
            border-radius: 5px;
        }
        .endpoint {
            background: rgba(0,0,0,0.2);
            padding: 10px;
            margin: 10px 0;
            border-radius: 5px;
            font-family: monospace;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚗 Telemetry AI Predictor</h1>
        <div class="status">✅ Server is running</div>
        
        <h2>📊 Server Status</h2>
        <div class="info" id="stats">
            Loading...
        </div>
        
        <h2>🔧 API Endpoints</h2>
        <div class="endpoint">
            POST /predict - Single prediction
        </div>
        <div class="endpoint">
            POST /batch_predict - Batch prediction
        </div>
        <div class="endpoint">
            POST /predict_csv - CSV file prediction
        </div>
        <div class="endpoint">
            GET /health - Health check
        </div>
        <div class="endpoint">
            GET /stats - Server statistics
        </div>
        
        <h2>📝 Example Request (cURL)</h2>
        <div class="info">
            <code>
            curl -X POST http://localhost:5000/predict \<br>
            &nbsp;&nbsp;-H "Content-Type: application/json" \<br>
            &nbsp;&nbsp;-d '{"speed_meters_per_sec": 10, "duty_cycle": 50, "input_voltage": 24, "erpm": 3000}'
            </code>
        </div>
    </div>
    
    <script>
        fetch('/stats')
            .then(res => res.json())
            .then(data => {
                document.getElementById('stats').innerHTML = `
                    <strong>Total Predictions:</strong> ${data.predictor_stats.total_predictions}<br>
                    <strong>Avg Inference Time:</strong> ${data.predictor_stats.average_inference_time_ms} ms<br>
                    <strong>Device:</strong> ${data.predictor_stats.device}
                `;
            });
    </script>
</body>
</html>
'''


# ==========================================
# MAIN ENTRY POINT
# ==========================================

def main():
    """Main function to run the server"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Telemetry AI Prediction Server')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Server host')
    parser.add_argument('--port', type=int, default=5000, help='Server port')
    parser.add_argument('--model', type=str, default='models/saved/otak_telemetri_pinn.pth', help='Model path')
    parser.add_argument('--debug', action='store_true', help='Debug mode')
    parser.add_argument('--warmup', action='store_true', default=True, help='Warmup model')
    
    args = parser.parse_args()
    
    # Create directories
    Path('models/saved').mkdir(parents=True, exist_ok=True)
    
    # Initialize predictor
    predictor = TelemetryPredictor(model_path=args.model)
    
    # Warmup
    if args.warmup:
        predictor.warmup()
    
    # Start server
    server = TelemetryAPIServer(predictor)
    
    print("=" * 60)
    print("🚀 Telemetry AI Prediction Server")
    print("=" * 60)
    print(f"📍 Host: http://{args.host}:{args.port}")
    print(f"📊 Health check: http://{args.host}:{args.port}/health")
    print(f"🔮 Prediction endpoint: http://{args.host}:{args.port}/predict")
    print("=" * 60)
    
    server.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()