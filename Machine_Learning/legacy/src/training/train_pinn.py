"""
Training script untuk Physics-Informed Neural Network (PINN)
Menggabungkan data-driven learning dengan constraint fisika kendaraan
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from pathlib import Path
import sys
import logging
from datetime import datetime

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

# Import custom modules
try:
    from src.models.pinn_architecture import PINNArchitecture, count_parameters
    from config import load_config
except ImportError:
    # Fallback jika import gagal
    print("Warning: Could not import custom modules, using local implementation")
    load_config = lambda: {}
    PINNArchitecture = None

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==========================================
# 1. PERSIAPAN DATA
# ==========================================

class TelemetryDataProcessor:
    """Class untuk memproses data telemetri sebelum training"""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.scaler_X = None
        self.scaler_y = None
        self.feature_columns = None
        self.target_columns = None
        
    def load_data(self, filepath):
        """Load dataset dari CSV"""
        logger.info(f"Loading data from {filepath}")
        
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Dataset not found: {filepath}")
        
        df = pd.read_csv(filepath)
        logger.info(f"Loaded {len(df)} rows with {len(df.columns)} columns")
        
        # Check for expected columns (flexible naming)
        possible_features = {
            'speed': ['speed_meters_per_sec', 'speed_kmh', 'speed', 'velocity'],
            'duty_cycle': ['duty_cycle', 'throttle_percent', 'throttle'],
            'voltage': ['input_voltage', 'voltage', 'v_bat', 'battery_voltage'],
            'erpm': ['erpm', 'rpm', 'motor_rpm', 'engine_rpm'],
            'temp_motor': ['temp_motor', 'motor_temp', 'temperature_motor'],
            'temp_battery': ['temp_battery', 'battery_temp', 'temperature_battery']
        }
        
        possible_targets = {
            'current_in': ['current_in', 'battery_current', 'current_battery'],
            'current_motor': ['current_motor', 'motor_current', 'phase_current'],
            'motor_efficiency': ['efficiency', 'motor_efficiency', 'eff'],
            'battery_loss': ['battery_loss', 'loss_battery', 'i2r_loss'],
            'energy_consumption': ['energy_consumption', 'energy_cons', 'wh_per_km']
        }
        
        # Find actual column names
        features = []
        for key, candidates in possible_features.items():
            found = False
            for col in candidates:
                if col in df.columns:
                    features.append(col)
                    found = True
                    break
            if not found:
                logger.warning(f"Could not find column for {key}, using placeholder")
                # Create placeholder column if missing
                if key == 'temp_motor' or key == 'temp_battery':
                    df[key] = 25.0  # Default suhu 25°C
                    features.append(key)
                else:
                    logger.error(f"Required feature {key} not found!")
        
        targets = []
        for key, candidates in possible_targets.items():
            found = False
            for col in candidates:
                if col in df.columns:
                    targets.append(col)
                    found = True
                    break
            if not found:
                logger.warning(f"Could not find column for {key}")
                # Create placeholder for missing targets
                if key == 'motor_efficiency':
                    df[key] = 85.0  # Default efisiensi 85%
                    targets.append(key)
                elif key == 'battery_loss':
                    df[key] = 10.0  # Default loss 10W
                    targets.append(key)
                elif key == 'energy_consumption':
                    df[key] = 50.0  # Default konsumsi 50 Wh/km
                    targets.append(key)
        
        self.feature_columns = features
        self.target_columns = targets
        
        X = df[features].values
        y = df[targets].values
        
        logger.info(f"Features: {features}")
        logger.info(f"Targets: {targets}")
        logger.info(f"X shape: {X.shape}, y shape: {y.shape}")
        
        return X, y, df
    
    def normalize_data(self, X, y, fit=True):
        """Normalize data using MinMaxScaler (0-1 range)"""
        if fit:
            self.scaler_X = MinMaxScaler()
            self.scaler_y = MinMaxScaler()
            X_scaled = self.scaler_X.fit_transform(X)
            y_scaled = self.scaler_y.fit_transform(y)
        else:
            if self.scaler_X is None or self.scaler_y is None:
                raise ValueError("Scalers not fitted. Please fit on training data first.")
            X_scaled = self.scaler_X.transform(X)
            y_scaled = self.scaler_y.transform(y)
        
        return X_scaled, y_scaled
    
    def inverse_transform_predictions(self, y_scaled):
        """Convert scaled predictions back to original scale"""
        if self.scaler_y is None:
            raise ValueError("Scaler not fitted")
        return self.scaler_y.inverse_transform(y_scaled)


# ==========================================
# 2. LOSS FUNCTION (DENGAN PHYSICS CONSTRAINTS)
# ==========================================

class PhysicsAwareLoss(nn.Module):
    """
    Loss function dengan adaptive physics weights berdasarkan kecepatan
    """
    
    def __init__(self, physics_weight=0.5):
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.physics_weight = physics_weight
        
    def forward(self, predictions, targets, input_features, model=None, epoch=None):
        """
        predictions: [batch, 5] current_in, current_motor, efficiency, battery_loss, energy_cons
        targets: [batch, 5] target values
        input_features: [batch, 6] speed, duty, voltage, erpm, temp_motor, temp_battery
        """
        # 1. Data Loss (MSE)
        data_loss = self.mse_loss(predictions, targets)
        
        # 2. Adaptive Physics Weight berdasarkan kecepatan
        speed = input_features[:, 0:1]  # Kecepatan (m/s)
        avg_speed = speed.mean().item()
        speed_threshold = 15.0  # 54 km/h
        
        if avg_speed > speed_threshold:
            # Kecepatan tinggi (straight) → drag lebih penting
            weight_drag = 0.7
            weight_rolling = 0.3
        else:
            # Kecepatan rendah (tikungan) → rolling lebih penting
            weight_drag = 0.3
            weight_rolling = 0.7
        
        # 3. Physics Loss dari model
        if model is not None and hasattr(model, 'physics_loss'):
            physics_loss = model.physics_loss(
                input_features, 
                predictions,
                weight_drag=weight_drag,
                weight_rolling=weight_rolling
            )
        else:
            # Fallback physics loss sederhana
            voltage = input_features[:, 2]
            duty_cycle = input_features[:, 1]
            pred_current_in = predictions[:, 0]
            pred_current_motor = predictions[:, 1]
            
            power_in = voltage * pred_current_in
            power_motor = (voltage * duty_cycle) * pred_current_motor
            physics_violation = torch.relu(power_motor - power_in + 0.01)
            physics_loss = torch.mean(physics_violation)
        
        # Adaptive weight berdasarkan epoch
        adaptive_weight = self.physics_weight
        if epoch is not None and epoch > 200:
            adaptive_weight = self.physics_weight * 0.5
        
        # Total loss
        total_loss = data_loss + adaptive_weight * physics_loss
        
        return total_loss, {
            'data_loss': data_loss.item(),
            'physics_loss': physics_loss.item() if isinstance(physics_loss, torch.Tensor) else physics_loss,
            'weight_drag': weight_drag,
            'weight_rolling': weight_rolling
        }


# ==========================================
# 3. TRAINER CLASS
# ==========================================

class PINNTrainer:
    """Class untuk melatih PINN model"""
    
    def __init__(self, model, config=None):
        self.model = model
        self.config = config or {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Training parameters
        self.learning_rate = self.config.get('learning_rate', 0.001)
        self.epochs = self.config.get('epochs', 500)
        
        # Setup optimizer and loss
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=20, verbose=True
        )
        self.criterion = PhysicsAwareLoss(
            physics_weight=self.config.get('physics_weight', 0.5),
            smoothness_weight=self.config.get('smoothness_weight', 0.1)
        )
        
        # History tracking
        self.train_losses = []
        self.val_losses = []
        self.loss_components = []
        
        logger.info(f"Using device: {self.device}")
        logger.info(f"Model parameters: {count_parameters(model):,}")
        
    def train_epoch(self, train_loader, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        loss_dict_accumulated = {}
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(self.device)
            batch_y = batch_y.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions = self.model(batch_X)
            
            # Calculate loss
            loss, loss_components = self.criterion(predictions, batch_y, batch_X, self.model, epoch)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping untuk stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Accumulate loss components
            for key, value in loss_components.items():
                loss_dict_accumulated[key] = loss_dict_accumulated.get(key, 0) + value
        
        avg_loss = total_loss / len(train_loader)
        
        # Average loss components
        for key in loss_dict_accumulated:
            loss_dict_accumulated[key] /= len(train_loader)
        
        return avg_loss, loss_dict_accumulated
    
    def validate(self, val_loader):
        """Validate model on validation set"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                predictions = self.model(batch_X)
                loss, _ = self.criterion(predictions, batch_y, batch_X)
                total_loss += loss.item()
        
        return total_loss / len(val_loader)
    
    def train(self, train_loader, val_loader=None, save_path='models/saved/otak_telemetri_pinn.pth'):
        """Full training loop"""
        logger.info("Starting training...")
        logger.info("=" * 60)
        
        best_val_loss = float('inf')
        
        for epoch in range(self.epochs):
            # Training
            train_loss, loss_components = self.train_epoch(train_loader, epoch)
            self.train_losses.append(train_loss)
            
            # Validation
            if val_loader:
                val_loss = self.validate(val_loader)
                self.val_losses.append(val_loss)
                self.scheduler.step(val_loss)
                
                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_model(save_path)
                    
                log_msg = f"Epoch {epoch+1}/{self.epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
            else:
                self.scheduler.step(train_loss)
                log_msg = f"Epoch {epoch+1}/{self.epochs} | Train Loss: {train_loss:.6f}"
            
            # Add loss components to log
            log_msg += f" | Data: {loss_components['data_loss']:.4f} | Physics: {loss_components['physics_loss']:.4f}"
            
            # Print every 10 epochs
            if (epoch + 1) % 10 == 0:
                logger.info(log_msg)
            
            self.loss_components.append(loss_components)
        
        logger.info("=" * 60)
        logger.info("Training completed!")
        
        # Save final model
        self.save_model(save_path.replace('.pth', '_final.pth'))
        
        return self.train_losses, self.val_losses
    
    def save_model(self, path):
        """Save model checkpoint"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'config': self.config
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        logger.info(f"Model loaded from {path}")
    
    def plot_losses(self, save_path='reports/figures/training_loss.png'):
        """Plot training and validation losses"""
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        plt.figure(figsize=(12, 5))
        
        # Plot 1: Overall losses
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='Train Loss', linewidth=2)
        if self.val_losses:
            plt.plot(self.val_losses, label='Validation Loss', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Loss components
        plt.subplot(1, 2, 2)
        if self.loss_components:
            epochs_range = range(1, len(self.loss_components) + 1)
            data_losses = [lc['data_loss'] for lc in self.loss_components]
            physics_losses = [lc['physics_loss'] for lc in self.loss_components]
            
            plt.plot(epochs_range, data_losses, label='Data Loss', linewidth=2)
            plt.plot(epochs_range, physics_losses, label='Physics Loss', linewidth=2)
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Loss Components')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        logger.info(f"Loss plot saved to {save_path}")


# ==========================================
# 4. SIMPLE PINN MODEL (Fallback jika import gagal)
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
# 5. MAIN TRAINING FUNCTION
# ==========================================

def main():
    """Main training function"""
    
    # Load config
    try:
        config = load_config()
        pinn_config = config.get('pinn', {}).get('training', {})
    except:
        config = {}
        pinn_config = {
            'epochs': 500,
            'batch_size': 64,
            'learning_rate': 0.001,
            'physics_weight': 0.5
        }
    
    # Setup paths
    data_path = Path('data/processed/dataset_telemetry_gabungan_bersih.csv')
    if not data_path.exists():
        alt_paths = [
            'dataset_telemetry_gabungan_bersih.csv',
            '../data/processed/dataset_telemetry_gabungan_bersih.csv',
        ]
        for alt_path in alt_paths:
            if Path(alt_path).exists():
                data_path = Path(alt_path)
                break
        else:
            print("Error: Dataset not found!")
            return
    
    # Process data
    processor = TelemetryDataProcessor(config)
    X, y, df = processor.load_data(str(data_path))
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, shuffle=True
    )
    
    # Normalize
    X_train_scaled, y_train_scaled = processor.normalize_data(X_train, y_train, fit=True)
    X_val_scaled, y_val_scaled = processor.normalize_data(X_val, y_val, fit=False)
    
    # Create DataLoaders
    train_dataset = TensorDataset(
        torch.tensor(X_train_scaled, dtype=torch.float32),
        torch.tensor(y_train_scaled, dtype=torch.float32)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val_scaled, dtype=torch.float32),
        torch.tensor(y_val_scaled, dtype=torch.float32)
    )
    
    batch_size = pinn_config.get('batch_size', 64)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")
    
    # Create model dengan input_dim=6, output_dim=5
    if PINNArchitecture is not None:
        model = PINNArchitecture(
            input_dim=6,           # speed, duty, voltage, erpm, temp_motor, temp_battery
            hidden_dims=[64, 128, 64],
            output_dim=5,          # current_in, current_motor, efficiency, battery_loss, energy_cons
            activation='gelu',
            dropout_rate=0.1
        )
    else:
        # Fallback: buat model dengan output 5
        model = SimplePINN(input_dim=6, hidden_dims=[64, 128, 64], output_dim=5)
    
    logger.info(f"Model created with {count_parameters(model):,} parameters")
    
    # Train model
    trainer = PINNTrainer(
        model,
        config={
            'epochs': pinn_config.get('epochs', 500),
            'learning_rate': pinn_config.get('learning_rate', 0.001),
            'physics_weight': pinn_config.get('physics_weight', 0.5)
        }
    )
    
    train_losses, val_losses = trainer.train(
        train_loader, 
        val_loader,
        save_path='models/saved/otak_telemetri_pinn.pth'
    )
    
    # Plot results
    trainer.plot_losses()
    
    # Final evaluation
    trainer.model.eval()
    with torch.no_grad():
        sample_X = torch.tensor(X_val_scaled[:10], dtype=torch.float32)
        sample_pred = trainer.model(sample_X).numpy()
        sample_actual = y_val_scaled[:10]
        
        pred_original = processor.inverse_transform_predictions(sample_pred)
        actual_original = processor.inverse_transform_predictions(sample_actual)
        
        print("\n" + "=" * 80)
        print("SAMPLE PREDICTIONS (Original Scale):")
        print("=" * 80)
        print(f"{'Idx':<4} {'Curr_In(A)':<14} {'Actual_In':<14} {'Curr_Motor(A)':<16} {'Actual_Motor':<16} {'Efficiency%':<12}")
        print("-" * 80)
        for i in range(min(5, len(pred_original))):
            print(f"{i:<4} {pred_original[i, 0]:<14.2f} {actual_original[i, 0]:<14.2f} "
                  f"{pred_original[i, 1]:<16.2f} {actual_original[i, 1]:<16.2f} "
                  f"{pred_original[i, 2]:<12.1f}")
    
    logger.info("Training completed successfully!")
    print("\n✅ Model saved to 'models/saved/otak_telemetri_pinn.pth'")