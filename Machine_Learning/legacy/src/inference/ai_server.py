"""
AI Server untuk Real-time Inference Telemetri Kendaraan
Menyediakan REST API untuk prediksi menggunakan model PINN yang sudah dilatih
Terintegrasi dengan Genetic Algorithm untuk rekomendasi strategi
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template_string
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
from functools import lru_cache
import threading
import queue
import os

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

# Import custom modules
try:
    from src.models.pinn_architecture import PINNArchitecture
    from config import load_config, get_config_value
    HAS_CUSTOM_MODULES = True
except ImportError:
    HAS_CUSTOM_MODULES = False
    print("Warning: Custom modules not found, using fallback implementations")

# ==========================================
# LOGGING SETUP
# ==========================================


@lru_cache(maxsize=128)
def get_cached_prediction(speed, duty, voltage, erpm):
    # Cached selama 1 detik
    return model.predict(...)


# Create logs directory
Path('logs').mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/ai_server.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==========================================
# MODEL DEFINITION (Fallback)
# ==========================================

class SimplePINN(nn.Module):
    """Simple PINN model (fallback jika pinn_architecture.py tidak tersedia)"""
    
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
    
    def forward(self, x):
        return self.net(x)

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
    
    def to_dict(self) -> dict:
        return {
            'speed_meters_per_sec': self.speed_meters_per_sec,
            'speed_kmh': self.speed_meters_per_sec * 3.6,
            'duty_cycle': self.duty_cycle,
            'duty_cycle_percent': self.duty_cycle * 100,
            'input_voltage': self.input_voltage,
            'erpm': self.erpm
        }
    
    @classmethod
    def from_dict(cls, data: dict):
        return cls(
            speed_meters_per_sec=float(data.get('speed_meters_per_sec', data.get('speed', 0))),
            duty_cycle=float(data.get('duty_cycle', data.get('throttle', 0))),
            input_voltage=float(data.get('input_voltage', data.get('voltage', 0))),
            erpm=float(data.get('erpm', data.get('rpm', 0)))
        )
    
    @classmethod
    def from_request(cls, request_data: dict):
        """Parse from various request formats"""
        # Support multiple field names
        speed = request_data.get('speed_meters_per_sec') or request_data.get('speed') or 0
        duty = request_data.get('duty_cycle') or request_data.get('throttle') or 0
        voltage = request_data.get('input_voltage') or request_data.get('voltage') or 0
        erpm = request_data.get('erpm') or request_data.get('rpm') or 0
        
        return cls(
            speed_meters_per_sec=float(speed),
            duty_cycle=float(duty),
            input_voltage=float(voltage),
            erpm=float(erpm)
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
        return {
            'current_in_amps': round(self.current_in_amps, 2),
            'current_motor_amps': round(self.current_motor_amps, 2),
            'power_in_watts': round(self.power_in_watts, 2),
            'power_motor_watts': round(self.power_motor_watts, 2),
            'efficiency_percent': round(self.efficiency_percent, 2),
            'confidence_score': round(self.confidence_score, 3),
            'inference_time_ms': self.inference_time_ms,
            'timestamp': self.timestamp
        }


# ==========================================
# PREDICTOR CLASS
# ==========================================

class TelemetryPredictor:
    """Class untuk melakukan inference dengan model PINN"""
    
    def __init__(self, 
                 model_path: str = 'models/saved/otak_telemetri_pinn.pth',
                 scaler_path: str = 'models/saved/scaler.npy',
                 config: dict = None):
        """
        Initialize predictor
        
        Args:
            model_path: Path ke model checkpoint
            scaler_path: Path ke saved scaler parameters
            config: Configuration dictionary
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        self.config = config or {}
        self.model_path = Path(model_path)
        self.scaler_path = Path(scaler_path)
        
        # Initialize model
        self.model = self._load_model()
        self.model.eval()
        
        # Load or create scaler
        self.scaler_X = self._load_or_create_scaler()
        
        # Statistics tracking
        self.prediction_count = 0
        self.total_inference_time = 0
        self.error_count = 0
        
        logger.info("TelemetryPredictor initialized successfully")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def _load_model(self) -> nn.Module:
        """Load trained model"""
        if not self.model_path.exists():
            logger.warning(f"Model not found at {self.model_path}, using untrained model")
            return SimplePINN(input_dim=4, hidden_dims=[32, 32], output_dim=2)
        
        try:
            # Create model
            model = SimplePINN(input_dim=4, hidden_dims=[32, 32], output_dim=2)
            
            # Load checkpoint
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.to(self.device)
            logger.info(f"Model loaded from {self.model_path}")
            return model
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            logger.warning("Using untrained model as fallback")
            return SimplePINN(input_dim=4, hidden_dims=[32, 32], output_dim=2)
    
    def _load_or_create_scaler(self):
        """Load scaler or create default one"""
        if self.scaler_path.exists():
            try:
                from sklearn.preprocessing import MinMaxScaler
                import pickle
                with open(self.scaler_path, 'rb') as f:
                    scaler = pickle.load(f)
                logger.info("Scaler loaded from file")
                return scaler
            except Exception as e:
                logger.warning(f"Could not load scaler: {e}")
        
        # Create default scaler
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        
        # Fit with reasonable defaults
        dummy_data = np.array([
            [5, 0.1, 24, 1000],   # Low range
            [10, 0.5, 48, 3000],  # Mid range  
            [15, 0.8, 72, 6000]   # High range
        ])
        scaler.fit(dummy_data)
        logger.info("Created default scaler")
        
        # Save for future use
        try:
            import pickle
            self.scaler_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.scaler_path, 'wb') as f:
                pickle.dump(scaler, f)
            logger.info(f"Scaler saved to {self.scaler_path}")
        except:
            pass
        
        return scaler
    
    def preprocess(self, input_array: np.ndarray) -> torch.Tensor:
        """
        Preprocess input data (normalization)
        
        Args:
            input_array: Raw input features [batch, 4]
        
        Returns:
            Normalized tensor
        """
        # Apply normalization
        input_scaled = self.scaler_X.transform(input_array)
        
        # Convert to tensor
        tensor = torch.tensor(input_scaled, dtype=torch.float32).to(self.device)
        return tensor
    
    def predict_single(self, telemetry_data: TelemetryData) -> PredictionResult:
        """
        Make prediction for single telemetry data point
        
        Args:
            telemetry_data: TelemetryData object
        
        Returns:
            PredictionResult object
        """
        start_time = time.time()
        
        try:
            # Convert to array and preprocess
            input_array = telemetry_data.to_array()
            input_tensor = self.preprocess(input_array)
            
            # Inference
            with torch.no_grad():
                output_tensor = self.model(input_tensor)
                output_array = output_tensor.cpu().numpy()
            
            # Get predictions
            current_in = float(output_array[0, 0])
            current_motor = float(output_array[0, 1])
            
            # Scale predictions to reasonable range if needed
            if current_in < 0 or current_in > 500:
                # Likely unscaled, apply heuristic scaling
                current_in = min(500, max(0, current_in * 500))
                current_motor = min(500, max(0, current_motor * 500))
            
            # Calculate derived metrics
            power_in = telemetry_data.input_voltage * current_in
            power_motor = (telemetry_data.input_voltage * telemetry_data.duty_cycle) * current_motor
            
            # Efficiency (0-100%)
            efficiency = (power_motor / (power_in + 0.001)) * 100
            efficiency = min(100, max(0, efficiency))
            
            # Calculate confidence score
            confidence = self._calculate_confidence(telemetry_data, current_in, current_motor)
            
            # Update statistics
            inference_time = (time.time() - start_time) * 1000
            self.prediction_count += 1
            self.total_inference_time += inference_time
            
            return PredictionResult(
                current_in_amps=round(current_in, 2),
                current_motor_amps=round(current_motor, 2),
                power_in_watts=round(power_in, 2),
                power_motor_watts=round(power_motor, 2),
                efficiency_percent=round(efficiency, 2),
                confidence_score=confidence,
                inference_time_ms=round(inference_time, 2),
                timestamp=datetime.now().isoformat()
            )
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            self.error_count += 1
            
            # Return error result
            return PredictionResult(
                current_in_amps=0,
                current_motor_amps=0,
                power_in_watts=0,
                power_motor_watts=0,
                efficiency_percent=0,
                confidence_score=0,
                inference_time_ms=(time.time() - start_time) * 1000,
                timestamp=datetime.now().isoformat()
            )
    
    def predict_batch(self, telemetry_list: List[TelemetryData]) -> List[PredictionResult]:
        """
        Make predictions for multiple telemetry data points
        """
        results = []
        for telemetry in telemetry_list:
            results.append(self.predict_single(telemetry))
        return results
    
    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Make predictions for DataFrame input
        
        Args:
            df: DataFrame with required columns
        
        Returns:
            DataFrame with predictions added
        """
        results = []
        
        for _, row in df.iterrows():
            telemetry = TelemetryData(
                speed_meters_per_sec=row.get('speed_meters_per_sec', row.get('speed', 0)),
                duty_cycle=row.get('duty_cycle', row.get('throttle', 0)),
                input_voltage=row.get('input_voltage', row.get('voltage', 0)),
                erpm=row.get('erpm', row.get('rpm', 0))
            )
            pred = self.predict_single(telemetry)
            results.append(pred)
        
        # Add predictions to dataframe
        df['pred_current_in'] = [r.current_in_amps for r in results]
        df['pred_current_motor'] = [r.current_motor_amps for r in results]
        df['pred_power_in'] = [r.power_in_watts for r in results]
        df['pred_efficiency'] = [r.efficiency_percent for r in results]
        
        return df
    
    def _calculate_confidence(self, telemetry: TelemetryData, current_in: float, current_motor: float) -> float:
        """
        Calculate confidence score for prediction
        """
        confidence = 1.0
        
        # Check input ranges
        if telemetry.speed_meters_per_sec < 0 or telemetry.speed_meters_per_sec > 30:
            confidence *= 0.7
        if telemetry.duty_cycle < 0 or telemetry.duty_cycle > 1:
            confidence *= 0.5
        if telemetry.input_voltage < 0 or telemetry.input_voltage > 100:
            confidence *= 0.8
        if telemetry.erpm < 0 or telemetry.erpm > 15000:
            confidence *= 0.8
        
        # Check output reasonability
        if current_in < 0 or current_in > 500:
            confidence *= 0.7
        if current_motor < 0 or current_motor > 500:
            confidence *= 0.7
        
        # Penalty for extreme values
        if current_in < 5:  # Too low current
            confidence *= 0.9
        if current_in > 300:  # Too high current
            confidence *= 0.85
        
        return round(min(1.0, max(0, confidence)), 3)
    
    def get_stats(self) -> Dict:
        """Get prediction statistics"""
        avg_time = self.total_inference_time / self.prediction_count if self.prediction_count > 0 else 0
        return {
            'total_predictions': self.prediction_count,
            'error_count': self.error_count,
            'average_inference_time_ms': round(avg_time, 2),
            'device': str(self.device),
            'model_parameters': sum(p.numel() for p in self.model.parameters()),
            'model_path': str(self.model_path),
            'status': 'healthy' if self.error_count < self.prediction_count * 0.1 else 'degraded'
        }
    
    def warmup(self):
        """Warmup model untuk mengurangi latency pada prediksi pertama"""
        logger.info("Warming up model...")
        dummy_data = TelemetryData(
            speed_meters_per_sec=10,
            duty_cycle=0.5,
            input_voltage=48,
            erpm=3000
        )
        _ = self.predict_single(dummy_data)
        logger.info("Warmup complete")


# ==========================================
# FLASK API SERVER
# ==========================================

# HTML Template for home page
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Telemetry AI Predictor - PINN Server</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        
        .header {
            text-align: center;
            color: white;
            margin-bottom: 30px;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        
        .header p {
            font-size: 1.1em;
            opacity: 0.9;
        }
        
        .card {
            background: white;
            border-radius: 20px;
            padding: 25px;
            margin-bottom: 20px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        }
        
        .card h2 {
            color: #333;
            margin-bottom: 15px;
            border-left: 4px solid #667eea;
            padding-left: 15px;
        }
        
        .status-badge {
            display: inline-block;
            padding: 8px 16px;
            border-radius: 20px;
            font-size: 0.85em;
            font-weight: bold;
        }
        
        .status-healthy {
            background: #4CAF50;
            color: white;
        }
        
        .endpoint {
            background: #f5f5f5;
            padding: 12px 15px;
            margin: 10px 0;
            border-radius: 10px;
            font-family: 'Courier New', monospace;
            display: flex;
            align-items: center;
            gap: 15px;
            flex-wrap: wrap;
        }
        
        .method {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 6px;
            font-weight: bold;
            font-size: 0.8em;
        }
        
        .method-post { background: #4CAF50; color: white; }
        .method-get { background: #2196F3; color: white; }
        
        .url {
            color: #666;
            flex: 1;
        }
        
        .description {
            color: #888;
            font-size: 0.9em;
        }
        
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-top: 15px;
        }
        
        .stat-item {
            background: #f8f9fa;
            padding: 15px;
            border-radius: 10px;
            text-align: center;
        }
        
        .stat-value {
            font-size: 1.8em;
            font-weight: bold;
            color: #667eea;
        }
        
        .stat-label {
            color: #666;
            font-size: 0.85em;
            margin-top: 5px;
        }
        
        .example {
            background: #1e1e1e;
            color: #d4d4d4;
            padding: 15px;
            border-radius: 10px;
            font-family: 'Courier New', monospace;
            font-size: 0.9em;
            overflow-x: auto;
        }
        
        .footer {
            text-align: center;
            color: white;
            margin-top: 30px;
            opacity: 0.8;
        }
        
        @media (max-width: 768px) {
            .header h1 { font-size: 1.8em; }
            .endpoint { flex-direction: column; align-items: flex-start; }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🚗 Telemetry AI Predictor</h1>
            <p>Physics-Informed Neural Network (PINN) Server for Vehicle Telemetry</p>
        </div>
        
        <div class="card">
            <h2>📊 Server Status</h2>
            <div class="stats-grid" id="stats">
                <div class="stat-item">
                    <div class="stat-value" id="status-text">Loading...</div>
                    <div class="stat-label">Status</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value" id="predictions">-</div>
                    <div class="stat-label">Total Predictions</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value" id="avg-time">-</div>
                    <div class="stat-label">Avg Inference (ms)</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value" id="device">-</div>
                    <div class="stat-label">Device</div>
                </div>
            </div>
        </div>
        
        <div class="card">
            <h2>🔧 API Endpoints</h2>
            
            <div class="endpoint">
                <span class="method method-post">POST</span>
                <span class="url">/predict</span>
                <span class="description">Single prediction</span>
            </div>
            
            <div class="endpoint">
                <span class="method method-post">POST</span>
                <span class="url">/batch_predict</span>
                <span class="description">Batch prediction (multiple points)</span>
            </div>
            
            <div class="endpoint">
                <span class="method method-post">POST</span>
                <span class="url">/predict_csv</span>
                <span class="description">Upload CSV file for batch prediction</span>
            </div>
            
            <div class="endpoint">
                <span class="method method-get">GET</span>
                <span class="url">/health</span>
                <span class="description">Health check</span>
            </div>
            
            <div class="endpoint">
                <span class="method method-get">GET</span>
                <span class="url">/stats</span>
                <span class="description">Server statistics</span>
            </div>
            
            <div class="endpoint">
                <span class="method method-get">GET</span>
                <span class="url">/model_info</span>
                <span class="description">Model information</span>
            </div>
        </div>
        
        <div class="card">
            <h2>📝 Example Request (cURL)</h2>
            <div class="example">
                curl -X POST http://localhost:5000/predict \<br>
                &nbsp;&nbsp;-H "Content-Type: application/json" \<br>
                &nbsp;&nbsp;-d '{<br>
                &nbsp;&nbsp;&nbsp;&nbsp;"speed_meters_per_sec": 10.5,<br>
                &nbsp;&nbsp;&nbsp;&nbsp;"duty_cycle": 0.75,<br>
                &nbsp;&nbsp;&nbsp;&nbsp;"input_voltage": 48,<br>
                &nbsp;&nbsp;&nbsp;&nbsp;"erpm": 4500<br>
                &nbsp;&nbsp;}'
            </div>
        </div>
        
        <div class="card">
            <h2>🐍 Example Request (Python)</h2>
            <div class="example">
                import requests<br><br>
                data = {<br>
                &nbsp;&nbsp;&nbsp;&nbsp;"speed_meters_per_sec": 10.5,<br>
                &nbsp;&nbsp;&nbsp;&nbsp;"duty_cycle": 0.75,<br>
                &nbsp;&nbsp;&nbsp;&nbsp;"input_voltage": 48,<br>
                &nbsp;&nbsp;&nbsp;&nbsp;"erpm": 4500<br>
                }<br><br>
                response = requests.post("http://localhost:5000/predict", json=data)<br>
                print(response.json())
            </div>
        </div>
        
        <div class="footer">
            <p>Powered by PyTorch | PINN Architecture | Flask API</p>
        </div>
    </div>
    
    <script>
        function fetchStats() {
            fetch('/stats')
                .then(res => res.json())
                .then(data => {
                    document.getElementById('status-text').innerHTML = data.predictor_stats.status === 'healthy' ? '✅ Healthy' : '⚠️ Degraded';
                    document.getElementById('predictions').innerHTML = data.predictor_stats.total_predictions;
                    document.getElementById('avg-time').innerHTML = data.predictor_stats.average_inference_time_ms;
                    document.getElementById('device').innerHTML = data.predictor_stats.device;
                })
                .catch(err => {
                    document.getElementById('status-text').innerHTML = '❌ Error';
                });
        }
        
        fetchStats();
        setInterval(fetchStats, 5000);
    </script>
</body>
</html>
'''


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
        
        # Rate limiting
        self.request_timestamps = []
        self.rate_limit = self.config.get('rate_limit_per_minute', 100)
        
        # Setup routes
        self._setup_routes()
        
        logger.info("API Server initialized")
    
    def _setup_routes(self):
        """Setup API routes"""
        
        @self.app.route('/', methods=['GET'])
        def home():
            """Home page with API documentation"""
            return render_template_string(HTML_TEMPLATE)
        
        @self.app.route('/health', methods=['GET'])
        def health():
            """Health check endpoint"""
            return jsonify({
                'status': 'healthy',
                'timestamp': datetime.now().isoformat(),
                'model_loaded': True,
                'device': str(self.predictor.device),
                'uptime_seconds': time.time() - self.app.config.get('start_time', time.time())
            })
        
        @self.app.route('/predict', methods=['POST'])
        def predict():
            """Single prediction endpoint"""
            start_time = time.time()
            
            # Rate limiting check
            if not self._check_rate_limit():
                return jsonify({'error': 'Rate limit exceeded. Max 100 requests per minute.'}), 429
            
            try:
                # Parse request
                data = request.get_json()
                if not data:
                    return jsonify({'error': 'No JSON data provided'}), 400
                
                # Create TelemetryData object
                telemetry = TelemetryData.from_request(data)
                
                # Validate input
                if telemetry.speed_meters_per_sec <= 0:
                    return jsonify({'error': 'speed_meters_per_sec must be > 0'}), 400
                if telemetry.duty_cycle < 0 or telemetry.duty_cycle > 1:
                    return jsonify({'error': 'duty_cycle must be between 0 and 1'}), 400
                if telemetry.input_voltage <= 0:
                    return jsonify({'error': 'input_voltage must be > 0'}), 400
                if telemetry.erpm < 0:
                    return jsonify({'error': 'erpm must be >= 0'}), 400
                
                # Make prediction
                prediction = self.predictor.predict_single(telemetry)
                
                response_time = (time.time() - start_time) * 1000
                
                return jsonify({
                    'success': True,
                    'input': telemetry.to_dict(),
                    'prediction': prediction.to_dict(),
                    'request_id': str(int(time.time() * 1000)),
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
                if not data:
                    return jsonify({'error': 'No JSON data provided'}), 400
                
                # Handle different input formats
                if 'data' in data:
                    items = data['data']
                elif isinstance(data, list):
                    items = data
                else:
                    return jsonify({'error': 'Expected array or object with "data" field'}), 400
                
                if len(items) > 1000:
                    return jsonify({'error': 'Batch size too large. Max 1000 items.'}), 400
                
                telemetry_list = []
                for item in items:
                    telemetry_list.append(TelemetryData.from_request(item))
                
                predictions = self.predictor.predict_batch(telemetry_list)
                
                response_time = (time.time() - start_time) * 1000
                
                return jsonify({
                    'success': True,
                    'count': len(predictions),
                    'predictions': [p.to_dict() for p in predictions],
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
                    return jsonify({'error': 'No file provided. Use key "file" for CSV upload.'}), 400
                
                file = request.files['file']
                if file.filename == '':
                    return jsonify({'error': 'Empty filename'}), 400
                
                # Read CSV
                df = pd.read_csv(file)
                
                # Check required columns
                required_cols = ['speed_meters_per_sec', 'duty_cycle', 'input_voltage', 'erpm']
                missing_cols = [c for c in required_cols if c not in df.columns]
                
                # Try alternative column names
                col_mapping = {
                    'speed': 'speed_meters_per_sec',
                    'throttle': 'duty_cycle',
                    'voltage': 'input_voltage',
                    'rpm': 'erpm'
                }
                
                for old, new in col_mapping.items():
                    if old in df.columns and new not in df.columns:
                        df[new] = df[old]
                        if new in missing_cols:
                            missing_cols.remove(new)
                
                if missing_cols:
                    return jsonify({'error': f'Missing columns: {missing_cols}'}), 400
                
                # Make predictions
                results_df = self.predictor.predict_dataframe(df)
                
                # Convert to response (limit rows for performance)
                max_rows = 1000
                if len(results_df) > max_rows:
                    results_df = results_df.head(max_rows)
                    warning = f"Response limited to {max_rows} rows"
                else:
                    warning = None
                
                return jsonify({
                    'success': True,
                    'count': len(results_df),
                    'predictions': results_df.to_dict(orient='records'),
                    'warning': warning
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
                    'rate_limit_per_minute': self.rate_limit,
                    'recent_requests': len(self.request_timestamps),
                    'timestamp': datetime.now().isoformat()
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
                'output_dim': 2,
                'input_features': ['speed_meters_per_sec', 'duty_cycle', 'input_voltage', 'erpm'],
                'output_features': ['current_in_amps', 'current_motor_amps']
            })
        
        @self.app.errorhandler(404)
        def not_found(error):
            return jsonify({'error': 'Endpoint not found'}), 404
        
        @self.app.errorhandler(500)
        def internal_error(error):
            return jsonify({'error': 'Internal server error'}), 500
    
    def _check_rate_limit(self) -> bool:
        """Check if request is within rate limit"""
        current_time = time.time()
        # Remove timestamps older than 1 minute
        self.request_timestamps = [t for t in self.request_timestamps if current_time - t < 60]
        
        if len(self.request_timestamps) >= self.rate_limit:
            return False
        
        self.request_timestamps.append(current_time)
        return True
    
    def run(self, host='0.0.0.0', port=5000, debug=False, threaded=True):
        """Run the Flask server"""
        # Store start time
        self.app.config['start_time'] = time.time()
        
        print("\n" + "=" * 70)
        print("🚀 TELEMETRY AI PREDICTION SERVER")
        print("=" * 70)
        print(f"📍 Host: http://{host}:{port}")
        print(f"📊 Health check: http://{host}:{port}/health")
        print(f"🔮 Prediction endpoint: http://{host}:{port}/predict")
        print(f"📈 Stats: http://{host}:{port}/stats")
        print(f"📚 API docs: http://{host}:{port}/")
        print("=" * 70)
        print("Press CTRL+C to stop the server")
        print("=" * 70 + "\n")
        
        try:
            self.app.run(host=host, port=port, debug=debug, threaded=threaded)
        except KeyboardInterrupt:
            print("\n👋 Server stopped by user")
        except Exception as e:
            logger.error(f"Server error: {e}")
            raise


# ==========================================
# MAIN ENTRY POINT
# ==========================================

def main():
    """Main function to run the server"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Telemetry AI Prediction Server')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Server host (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=5000, help='Server port (default: 5000)')
    parser.add_argument('--model', type=str, default='models/saved/otak_telemetri_pinn.pth', 
                       help='Path to model file')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--no-warmup', action='store_true', help='Skip model warmup')
    
    args = parser.parse_args()
    
    # Create necessary directories
    Path('models/saved').mkdir(parents=True, exist_ok=True)
    Path('logs').mkdir(exist_ok=True)
    
    # Initialize predictor
    predictor = TelemetryPredictor(model_path=args.model)
    
    # Warmup (optional)
    if not args.no_warmup:
        predictor.warmup()
    
    # Start server
    server = TelemetryAPIServer(predictor)
    server.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()