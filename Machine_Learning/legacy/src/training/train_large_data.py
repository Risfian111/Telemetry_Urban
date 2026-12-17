"""
Training script untuk LARGE DATASET (jutaan baris)
Optimized untuk data VESC dengan 6 input, 5 output
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from pathlib import Path
import sys
import logging
import time
import gc
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

# Import model
try:
    from src.models.pinn_architecture import PINNArchitecture
    HAS_CUSTOM_MODEL = True
except ImportError:
    HAS_CUSTOM_MODEL = False
    print("⚠️ Warning: pinn_architecture.py not found, using SimplePINN")

# ==========================================
# LOGGING SETUP
# ==========================================

Path('logs').mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/training_large.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==========================================
# SIMPLE PINN (FALLBACK)
# ==========================================

class SimplePINN(nn.Module):
    """Simple PINN model - fallback jika pinn_architecture.py tidak tersedia"""
    
    def __init__(self, input_dim=6, hidden_dims=[128, 256, 128], output_dim=5, dropout_rate=0.1):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
        
        # Parameter untuk physics
        self.r_battery = nn.Parameter(torch.tensor(0.035))
        self.r_motor = nn.Parameter(torch.tensor(0.07))
        
    def forward(self, x):
        return self.network(x)
    
    def physics_loss(self, x, predictions, weight_drag=0.5, weight_rolling=0.5):
        """Physics loss dengan adaptive weights"""
        
        # Ekstraksi input
        speed = x[:, 0:1]
        duty_cycle = x[:, 1:2]
        voltage = x[:, 2:3]
        
        # Ekstraksi prediksi
        pred_current_in = predictions[:, 0:1]
        pred_current_motor = predictions[:, 1:2]
        
        # Parameter fisika (untuk SEM)
        mass_kg = 180.0
        gravity = 9.81
        crr = 0.006
        rho_air = 1.165
        cd = 0.18
        frontal_area = 0.9
        
        # Rolling resistance
        rolling_power = crr * mass_kg * gravity * speed
        rolling_loss = rolling_power.mean()
        
        # Aerodynamic drag
        drag_power = 0.5 * rho_air * cd * frontal_area * (speed ** 3)
        drag_loss = drag_power.mean()
        
        # Battery losses
        battery_loss_calc = (pred_current_in ** 2) * torch.abs(self.r_battery)
        
        # Power balance
        power_in = voltage * pred_current_in
        power_balance_error = torch.relu(-power_in).mean()
        
        # Current penalty
        current_penalty = torch.relu(-pred_current_in).mean() + torch.relu(-pred_current_motor).mean()
        
        # Total physics loss
        total_physics = (
            0.3 * power_balance_error +
            0.2 * current_penalty +
            weight_rolling * rolling_loss +
            weight_drag * drag_loss +
            0.1 * torch.abs(battery_loss_calc).mean()
        )
        
        return total_physics


# ==========================================
# 1. DATA LOADER UNTUK BANYAK DATA
# ==========================================

class LargeDataLoader:
    """Loader untuk dataset besar (jutaan baris)"""
    
    def __init__(self, chunk_size=50000):
        self.chunk_size = chunk_size
        self.scaler_X = None
        self.scaler_y = None
        
    def get_file_info(self, filepath):
        """Dapatkan info file tanpa load semua"""
        try:
            # Baca header dulu
            df_header = pd.read_csv(filepath, nrows=0)
            columns = df_header.columns.tolist()
            
            # Hitung baris (estimasi)
            import subprocess
            result = subprocess.run(['wc', '-l', filepath], capture_output=True, text=True)
            total_rows = int(result.stdout.split()[0]) - 1
            
            logger.info(f"File info: {total_rows:,} rows, {len(columns)} columns")
            logger.info(f"Columns: {columns}")
            
            return total_rows, columns
        except:
            # Fallback: baca sample
            df_sample = pd.read_csv(filepath, nrows=1000)
            logger.info(f"Sample loaded: {len(df_sample)} rows")
            return None, df_sample.columns.tolist()
    
    def load_data_optimized(self, filepath, feature_cols, target_cols, 
                           use_sampling=True, sample_size=500000):
        """
        Load data dengan optimasi memory
        
        Args:
            filepath: Path ke file CSV
            feature_cols: List nama kolom fitur
            target_cols: List nama kolom target
            use_sampling: Apakah pakai sampling
            sample_size: Jumlah sampel maksimal
        """
        logger.info("="*60)
        logger.info("LOADING LARGE DATASET")
        logger.info("="*60)
        
        # Cek ukuran file
        file_size_mb = Path(filepath).stat().st_size / (1024 * 1024)
        logger.info(f"File size: {file_size_mb:.1f} MB")
        
        if use_sampling:
            # Baca sample dulu untuk estimasi
            logger.info(f"Sampling {sample_size:,} rows...")
            df = pd.read_csv(filepath, nrows=sample_size)
            logger.info(f"Sampled {len(df):,} rows")
        else:
            # Baca dalam chunks
            logger.info(f"Loading full data in chunks of {self.chunk_size}...")
            chunks = []
            for i, chunk in enumerate(pd.read_csv(filepath, chunksize=self.chunk_size)):
                chunks.append(chunk)
                if (i+1) % 10 == 0:
                    logger.info(f"  Loaded chunk {i+1}: {len(chunk)} rows")
            
            df = pd.concat(chunks, ignore_index=True)
            logger.info(f"Total loaded: {len(df):,} rows")
        
        # Optimasi memory
        df = self._optimize_memory(df)
        
        # Extract features and targets
        X = df[feature_cols].values.astype(np.float32)
        y = df[target_cols].values.astype(np.float32)
        
        logger.info(f"X shape: {X.shape}, y shape: {y.shape}")
        
        return X, y, df
    
    def _optimize_memory(self, df):
        """Optimasi penggunaan memory"""
        logger.info("Optimizing memory usage...")
        
        for col in df.select_dtypes(include=['float64']).columns:
            df[col] = df[col].astype('float32')
        
        for col in df.select_dtypes(include=['int64']).columns:
            df[col] = df[col].astype('int32')
        
        memory_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
        logger.info(f"DataFrame memory: {memory_mb:.1f} MB")
        
        return df
    
    def normalize_data(self, X, y, fit=True):
        """Normalisasi data"""
        if fit:
            self.scaler_X = MinMaxScaler()
            self.scaler_y = MinMaxScaler()
            X_scaled = self.scaler_X.fit_transform(X)
            y_scaled = self.scaler_y.fit_transform(y)
        else:
            X_scaled = self.scaler_X.transform(X)
            y_scaled = self.scaler_y.transform(y)
        
        return X_scaled.astype(np.float32), y_scaled.astype(np.float32)
    
    def inverse_transform(self, y_scaled):
        """Kembalikan ke skala asli"""
        return self.scaler_y.inverse_transform(y_scaled)


# ==========================================
# 2. OPTIMIZED DATALOADER
# ==========================================

def create_optimized_dataloader(X, y, batch_size=256, num_workers=4, shuffle=True):
    """Buat DataLoader dengan optimasi"""
    
    # Konversi ke tensor
    if isinstance(X, np.ndarray):
        X = torch.tensor(X, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.float32)
    
    dataset = TensorDataset(X, y)
    
    # Cek GPU availability
    pin_memory = torch.cuda.is_available()
    num_workers = min(num_workers, 8)  # Maks 8 workers
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=num_workers > 0
    )
    
    logger.info(f"DataLoader created: batch_size={batch_size}, workers={num_workers}, pin_memory={pin_memory}")
    
    return dataloader


# ==========================================
# 3. OPTIMIZED TRAINER
# ==========================================

class OptimizedTrainer:
    """Trainer dengan optimasi untuk data besar"""
    
    def __init__(self, model, device, use_amp=True):
        self.model = model
        self.device = device
        self.use_amp = use_amp and device.type == 'cuda'
        
        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()
            logger.info("Using Automatic Mixed Precision (AMP)")
    
    def train_epoch(self, train_loader, optimizer, criterion, epoch, physics_weight=0.5):
        """Training satu epoch dengan optimasi"""
        self.model.train()
        total_loss = 0
        total_data_loss = 0
        total_physics_loss = 0
        
        for batch_idx, (batch_X, batch_y) in enumerate(train_loader):
            # Move to device (non-blocking untuk async transfer)
            batch_X = batch_X.to(self.device, non_blocking=True)
            batch_y = batch_y.to(self.device, non_blocking=True)
            
            # Adaptive physics weight berdasarkan kecepatan
            speed = batch_X[:, 0:1]
            avg_speed = speed.mean().item()
            
            if avg_speed > 15.0:  # >54 km/h
                weight_drag = 0.7
                weight_rolling = 0.3
            else:
                weight_drag = 0.3
                weight_rolling = 0.7
            
            # Zero gradients (lebih efisien)
            optimizer.zero_grad(set_to_none=True)
            
            # Mixed precision training
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    predictions = self.model(batch_X)
                    
                    # Data loss
                    data_loss = nn.MSELoss()(predictions, batch_y)
                    
                    # Physics loss
                    if hasattr(self.model, 'physics_loss'):
                        physics_loss = self.model.physics_loss(
                            batch_X, predictions, weight_drag, weight_rolling
                        )
                    else:
                        physics_loss = torch.tensor(0.0, device=self.device)
                    
                    # Total loss
                    loss = data_loss + physics_weight * physics_loss
                
                # Backward dengan scaler
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                predictions = self.model(batch_X)
                data_loss = nn.MSELoss()(predictions, batch_y)
                
                if hasattr(self.model, 'physics_loss'):
                    physics_loss = self.model.physics_loss(
                        batch_X, predictions, weight_drag, weight_rolling
                    )
                else:
                    physics_loss = torch.tensor(0.0, device=self.device)
                
                loss = data_loss + physics_weight * physics_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
            
            total_loss += loss.item()
            total_data_loss += data_loss.item()
            total_physics_loss += physics_loss.item() if isinstance(physics_loss, torch.Tensor) else physics_loss
            
            # Progress logging
            if batch_idx % 100 == 0:
                logger.info(f"  Epoch {epoch} | Batch {batch_idx} | Loss: {loss.item():.4f}")
        
        n_batches = len(train_loader)
        return (total_loss/n_batches, total_data_loss/n_batches, 
                total_physics_loss/n_batches, weight_drag, weight_rolling)
    
    def validate(self, val_loader, criterion, physics_weight=0.5):
        """Validasi model"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)
                
                predictions = self.model(batch_X)
                data_loss = nn.MSELoss()(predictions, batch_y)
                
                if hasattr(self.model, 'physics_loss'):
                    speed = batch_X[:, 0:1]
                    avg_speed = speed.mean().item()
                    if avg_speed > 15.0:
                        physics_loss = self.model.physics_loss(batch_X, predictions, 0.7, 0.3)
                    else:
                        physics_loss = self.model.physics_loss(batch_X, predictions, 0.3, 0.7)
                else:
                    physics_loss = 0.0
                
                loss = data_loss + physics_weight * physics_loss
                total_loss += loss.item()
        
        return total_loss / len(val_loader)


# ==========================================
# 4. MAIN FUNCTION
# ==========================================

def main():
    """Main training function untuk large dataset"""
    
    print("="*70)
    print("🚀 TRAINING PINN UNTUK LARGE DATASET")
    print("="*70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # ==========================================
    # KONFIGURASI
    # ==========================================
    
    # Path dataset (sesuaikan dengan lokasi file Anda)
    DATA_PATH = Path('data/processed/dataset_telemetry_gabungan_bersih.csv')
    
    # Cek beberapa kemungkinan lokasi
    if not DATA_PATH.exists():
        alternatives = [
            Path('dataset_telemetry_gabungan_bersih.csv'),
            Path('../data/processed/dataset_telemetry_gabungan_bersih.csv'),
            Path('../../data/processed/dataset_telemetry_gabungan_bersih.csv'),
            Path('C:/ITS Surabaya/ITS Nogogeni/NOGOGENI 2026/Telemetry Electric/Machine_Learning/data/processed/dataset_telemetry_gabungan_bersih.csv')
        ]
        for alt in alternatives:
            if alt.exists():
                DATA_PATH = alt
                break
    
    if not DATA_PATH.exists():
        logger.error(f"Dataset not found! Tried: {DATA_PATH}")
        logger.info("Please place your CSV file in 'data/processed/' folder")
        return
    
    # Parameter training
    BATCH_SIZE = 256
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.001
    PHYSICS_WEIGHT = 0.5
    NUM_WORKERS = 4
    USE_SAMPLING = True
    SAMPLE_SIZE = 500000  # Maks 500k untuk training
    
    # Feature columns (6 input)
    feature_cols = [
        'speed_meters_per_sec',
        'duty_cycle', 
        'input_voltage',
        'erpm',
        'temp_motor',
    ]
    
    # Target columns (5 output)
    target_cols = [
        'current_in',
        'current_motor',
        'motor_efficiency',
        'battery_loss',
        'energy_consumption'
    ]
    
    # ==========================================
    # 1. LOAD DATA
    # ==========================================
    
    loader = LargeDataLoader(chunk_size=50000)
    
    # Cek apakah kolom tersedia
    _, columns = loader.get_file_info(DATA_PATH)
    if columns:
        available_features = [c for c in feature_cols if c in columns]
        available_targets = [c for c in target_cols if c in columns]
        
        logger.info(f"Available features: {available_features}")
        logger.info(f"Available targets: {available_targets}")
        
        if len(available_features) < 4:
            logger.warning("Some features missing, using available columns")
            feature_cols = available_features
        if len(available_targets) < 2:
            logger.warning("Some targets missing")
            target_cols = available_targets
    
    # Load data
    X, y, df = loader.load_data_optimized(
        DATA_PATH, 
        feature_cols, 
        target_cols,
        use_sampling=USE_SAMPLING,
        sample_size=SAMPLE_SIZE
    )
    
    # ==========================================
    # 2. NORMALIZE
    # ==========================================
    
    X_scaled, y_scaled = loader.normalize_data(X, y, fit=True)
    logger.info(f"Data normalized: X range [{X_scaled.min():.2f}, {X_scaled.max():.2f}]")
    
    # ==========================================
    # 3. TRAIN/VALIDATION SPLIT
    # ==========================================
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y_scaled, test_size=0.1, random_state=42
    )
    
    logger.info(f"Train size: {len(X_train):,}, Validation size: {len(X_val):,}")
    
    # ==========================================
    # 4. CREATE DATALOADER
    # ==========================================
    
    train_loader = create_optimized_dataloader(
        X_train, y_train, 
        batch_size=BATCH_SIZE, 
        num_workers=NUM_WORKERS,
        shuffle=True
    )
    
    val_loader = create_optimized_dataloader(
        X_val, y_val,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        shuffle=False
    )
    
    # ==========================================
    # 5. CREATE MODEL
    # ==========================================
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    if HAS_CUSTOM_MODEL:
        model = PINNArchitecture(
            input_dim=len(feature_cols),
            hidden_dims=[128, 256, 128, 64],
            output_dim=len(target_cols),
            dropout_rate=0.1
        )
    else:
        model = SimplePINN(
            input_dim=len(feature_cols),
            hidden_dims=[128, 256, 128],
            output_dim=len(target_cols),
            dropout_rate=0.1
        )
    
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {total_params:,}")
    
    # ==========================================
    # 6. OPTIMIZER & SCHEDULER
    # ==========================================
    
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    # ==========================================
    # 7. TRAINING
    # ==========================================
    
    trainer = OptimizedTrainer(model, device, use_amp=True)
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    logger.info("="*60)
    logger.info("STARTING TRAINING")
    logger.info("="*60)
    
    for epoch in range(NUM_EPOCHS):
        start_time = time.time()
        
        # Train
        train_loss, data_loss, physics_loss, w_drag, w_rolling = trainer.train_epoch(
            train_loader, optimizer, None, epoch, PHYSICS_WEIGHT
        )
        
        # Validate
        val_loss = trainer.validate(val_loader, None, PHYSICS_WEIGHT)
        
        # Scheduler step
        scheduler.step(val_loss)
        
        # Track losses
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            Path('models/saved').mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), 'models/saved/otak_telemetri_pinn_best.pth')
            logger.info(f"  ✅ Best model saved (val_loss: {val_loss:.6f})")
        
        # Logging setiap epoch
        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]['lr']
        
        logger.info(f"Epoch {epoch+1:3d}/{NUM_EPOCHS} | "
                   f"Loss: {train_loss:.6f} | "
                   f"Data: {data_loss:.6f} | "
                   f"Physics: {physics_loss:.6f} | "
                   f"Val: {val_loss:.6f} | "
                   f"LR: {current_lr:.6f} | "
                   f"Weights: D={w_drag}, R={w_rolling} | "
                   f"Time: {epoch_time:.1f}s")
        
        # Save checkpoint setiap 20 epoch
        if (epoch + 1) % 20 == 0:
            checkpoint_path = f'models/saved/checkpoint_epoch_{epoch+1}.pth'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, checkpoint_path)
            logger.info(f"  💾 Checkpoint saved: {checkpoint_path}")
        
        # Clean GPU cache
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()
    
    # ==========================================
    # 8. FINAL SAVE & PLOT
    # ==========================================
    
    # Save final model
    torch.save(model.state_dict(), 'models/saved/otak_telemetri_pinn.pth')
    logger.info("="*60)
    logger.info("✅ TRAINING COMPLETED!")
    logger.info(f"Best validation loss: {best_val_loss:.6f}")
    logger.info(f"Model saved to: models/saved/otak_telemetri_pinn.pth")
    logger.info("="*60)
    
    # Plot losses
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training History')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(train_losses[10:], label='Train Loss (after 10)', linewidth=2)
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (log scale)')
    plt.title('Training Loss (Log Scale)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    Path('reports/figures').mkdir(parents=True, exist_ok=True)
    plt.savefig('reports/figures/training_history_large.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # ==========================================
    # 9. SAMPLE PREDICTION
    # ==========================================
    
    model.eval()
    with torch.no_grad():
        sample_X = torch.tensor(X_val[:10], dtype=torch.float32).to(device)
        sample_pred = model(sample_X).cpu().numpy()
        sample_actual = y_val[:10]
        
        pred_original = loader.inverse_transform(sample_pred)
        actual_original = loader.inverse_transform(sample_actual)
        
        print("\n" + "="*80)
        print("📊 SAMPLE PREDICTIONS (Original Scale)")
        print("="*80)
        print(f"{'Idx':<4} {'Curr_In(A)':<14} {'Actual':<14} {'Curr_Motor(A)':<16} {'Actual':<16} {'Efficiency%':<12}")
        print("-"*80)
        
        for i in range(min(5, len(pred_original))):
            curr_in_pred = pred_original[i, 0] if pred_original.shape[1] > 0 else 0
            curr_in_act = actual_original[i, 0] if actual_original.shape[1] > 0 else 0
            curr_motor_pred = pred_original[i, 1] if pred_original.shape[1] > 1 else 0
            curr_motor_act = actual_original[i, 1] if actual_original.shape[1] > 1 else 0
            eff_pred = pred_original[i, 2] if pred_original.shape[1] > 2 else 0
            
            print(f"{i:<4} {curr_in_pred:<14.2f} {curr_in_act:<14.2f} "
                  f"{curr_motor_pred:<16.2f} {curr_motor_act:<16.2f} {eff_pred:<12.1f}")
    
    print("\n✅ All done!")


# ==========================================
# 5. ENTRY POINT
# ==========================================

if __name__ == "__main__":
    # Buat folder yang diperlukan
    Path('logs').mkdir(exist_ok=True)
    Path('models/saved').mkdir(parents=True, exist_ok=True)
    Path('reports/figures').mkdir(parents=True, exist_ok=True)
    Path('data/processed').mkdir(parents=True, exist_ok=True)
    
    main()