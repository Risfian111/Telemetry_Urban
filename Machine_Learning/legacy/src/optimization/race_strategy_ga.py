"""
Genetic Algorithm untuk Optimasi Strategi Balap
Menggunakan model PINN yang sudah dilatih untuk memprediksi konsumsi energi
DILENGKAPI DENGAN CORNERING STRATEGY UNTUK SIRKUIT LUSAIL
"""

import torch
import torch.nn as nn
import numpy as np
import random
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
import sys
import logging
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ==========================================
# 1. TRACK CONFIGURATION (LUSAIL CIRCUIT)
# ==========================================

@dataclass
class Corner:
    """Data tikungan di sirkuit Lusail"""
    name: str
    distance_from_start_m: float  # Jarak dari start (meter)
    entry_speed_ms: float          # Kecepatan masuk tikungan (m/s)
    apex_speed_ms: float           # Kecepatan di apex (m/s)
    exit_speed_ms: float           # Kecepatan keluar tikungan (m/s)
    length_m: float                # Panjang tikungan (meter)
    radius_m: float                # Radius tikungan (meter)
    is_left: bool                  # Tikungan kiri? (True=left, False=right)

    def to_dict(self):
        return {
            'name': self.name,
            'distance': self.distance_from_start_m,
            'entry_speed_kmh': self.entry_speed_ms * 3.6,
            'apex_speed_kmh': self.apex_speed_ms * 3.6,
            'exit_speed_kmh': self.exit_speed_ms * 3.6,
            'length': self.length_m,
            'radius': self.radius_m,
            'is_left': self.is_left
        }


class LusailTrack:
    """
    Konfigurasi Sirkuit Lusail untuk Shell Eco Marathon
    Data berdasarkan layout sirkuit Lusail, Qatar
    """
    
    def __init__(self, total_distance_m: float = 5380.0):  # Lusail panjang 5.38 km
        self.total_distance = total_distance_m
        self.corners = self._create_corners()
        
    def _create_corners(self) -> List[Corner]:
        """
        Data tikungan Lusail Circuit (untuk mobil hemat energi)
        Kecepatan disesuaikan untuk efisiensi, bukan race pace
        """
        corners = [
            Corner(
                name="Turn 1", distance_from_start_m=150.0,
                entry_speed_ms=12.0, apex_speed_ms=8.0, exit_speed_ms=10.0,
                length_m=80.0, radius_m=45.0, is_left=False
            ),
            Corner(
                name="Turn 2", distance_from_start_m=350.0,
                entry_speed_ms=14.0, apex_speed_ms=10.0, exit_speed_ms=12.0,
                length_m=100.0, radius_m=55.0, is_left=True
            ),
            Corner(
                name="Turn 3", distance_from_start_m=600.0,
                entry_speed_ms=10.0, apex_speed_ms=6.0, exit_speed_ms=8.0,
                length_m=70.0, radius_m=35.0, is_left=False
            ),
            Corner(
                name="Turn 4", distance_from_start_m=900.0,
                entry_speed_ms=15.0, apex_speed_ms=12.0, exit_speed_ms=14.0,
                length_m=120.0, radius_m=65.0, is_left=True
            ),
            Corner(
                name="Turn 5", distance_from_start_m=1300.0,
                entry_speed_ms=8.0, apex_speed_ms=5.0, exit_speed_ms=7.0,
                length_m=60.0, radius_m=25.0, is_left=False
            ),
            Corner(
                name="Turn 6", distance_from_start_m=1700.0,
                entry_speed_ms=16.0, apex_speed_ms=13.0, exit_speed_ms=15.0,
                length_m=110.0, radius_m=70.0, is_left=True
            ),
            Corner(
                name="Turn 7", distance_from_start_m=2200.0,
                entry_speed_ms=11.0, apex_speed_ms=7.0, exit_speed_ms=9.0,
                length_m=90.0, radius_m=40.0, is_left=False
            ),
            Corner(
                name="Turn 8", distance_from_start_m=2700.0,
                entry_speed_ms=18.0, apex_speed_ms=15.0, exit_speed_ms=17.0,
                length_m=130.0, radius_m=80.0, is_left=True
            ),
            Corner(
                name="Turn 9", distance_from_start_m=3300.0,
                entry_speed_ms=9.0, apex_speed_ms=5.5, exit_speed_ms=7.5,
                length_m=65.0, radius_m=30.0, is_left=False
            ),
            Corner(
                name="Turn 10", distance_from_start_m=3800.0,
                entry_speed_ms=13.0, apex_speed_ms=9.0, exit_speed_ms=11.0,
                length_m=95.0, radius_m=50.0, is_left=True
            ),
            Corner(
                name="Turn 11", distance_from_start_m=4300.0,
                entry_speed_ms=7.0, apex_speed_ms=4.0, exit_speed_ms=6.0,
                length_m=55.0, radius_m=20.0, is_left=False
            ),
            Corner(
                name="Turn 12", distance_from_start_m=4800.0,
                entry_speed_ms=12.0, apex_speed_ms=8.5, exit_speed_ms=10.5,
                length_m=85.0, radius_m=42.0, is_left=True
            ),
            Corner(
                name="Turn 13", distance_from_start_m=5200.0,
                entry_speed_ms=10.0, apex_speed_ms=6.5, exit_speed_ms=8.5,
                length_m=75.0, radius_m=38.0, is_left=False
            ),
        ]
        return corners
    
    def get_corner_at_distance(self, distance_m: float) -> Optional[Corner]:
        """Dapatkan tikungan berdasarkan jarak dari start"""
        for corner in self.corners:
            if abs(corner.distance_from_start_m - distance_m) < 50:
                return corner
        return None
    
    def get_speed_limit_at_position(self, distance_m: float) -> Optional[float]:
        """Dapatkan batas kecepatan maksimal di posisi tertentu"""
        corner = self.get_corner_at_distance(distance_m)
        if corner:
            # Di tikungan, batas kecepatan apex
            return corner.apex_speed_ms
        return None
    
    def is_in_corner(self, distance_m: float) -> bool:
        """Cek apakah posisi sedang di tikungan"""
        for corner in self.corners:
            corner_start = corner.distance_from_start_m - corner.length_m / 2
            corner_end = corner.distance_from_start_m + corner.length_m / 2
            if corner_start <= distance_m <= corner_end:
                return True
        return False
    
    def get_corner_penalty(self, speed_ms: float, distance_m: float, duty_cycle: float) -> float:
        """
        Hitung pinalti berdasarkan tikungan
        
        - Kecepatan terlalu tinggi di tikungan → pinalti besar
        - Throttle terlalu besar di tengah tikungan → pinalti (buang energi)
        """
        corner = self.get_corner_at_distance(distance_m)
        if corner is None:
            return 0.0
        
        penalty = 0.0
        
        # Pinalti kecepatan (harus ≤ apex speed)
        if speed_ms > corner.apex_speed_ms:
            speed_excess = speed_ms - corner.apex_speed_ms
            penalty += speed_excess * 10  # Pinalti linear
        
        # Pinalti throttle di tikungan (semakin besar throttle, semakin boros)
        if duty_cycle > 0.15:  # Idealnya di tikungan pakai 0-15% throttle
            throttle_penalty = (duty_cycle - 0.15) * 50
            penalty += throttle_penalty
        
        # Bonus jika kecepatan optimal (mendekati apex speed)
        if abs(speed_ms - corner.apex_speed_ms) < 0.5:
            penalty -= 5  # Bonus
        
        return max(0, penalty)
    
    def plot_track_map(self, save_path: str = 'reports/figures/lusail_track_map.png'):
        """Plot peta sirkuit dengan posisi tikungan"""
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Plot tikungan
        corner_distances = [c.distance_from_start_m for c in self.corners]
        corner_names = [c.name for c in self.corners]
        corner_speeds = [c.apex_speed_ms * 3.6 for c in self.corners]
        
        # Bar plot untuk kecepatan apex
        bars = ax.bar(corner_names, corner_speeds, color='skyblue', edgecolor='navy')
        
        # Highlight tikungan tajam (radius kecil)
        for i, corner in enumerate(self.corners):
            if corner.radius_m < 35:
                bars[i].set_color('salmon')
        
        ax.set_xlabel('Corner', fontsize=12)
        ax.set_ylabel('Apex Speed (km/h)', fontsize=12)
        ax.set_title('Lusail Circuit - Corner Apex Speeds (Efficiency Mode)', fontsize=14)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Rotate x labels
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Track map saved to {save_path}")


# ==========================================
# 2. MODEL PINN
# ==========================================

class TelemetryPINN(nn.Module):
    """Neural Network untuk prediksi arus baterai dan motor"""
    
    def __init__(self, input_dim=4, hidden_dims=[32, 32], output_dim=2):
        super(TelemetryPINN, self).__init__()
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
# 3. DATA CLASSES
# ==========================================

@dataclass
class RaceSegment:
    """Segment balap (5 meter)"""
    distance_m: float
    speed_ms: float
    duty_cycle: float
    time_s: float = 0.0
    current_in_a: float = 0.0
    current_motor_a: float = 0.0
    energy_wh: float = 0.0
    corner_penalty: float = 0.0  # Pinalti tikungan
    is_in_corner: bool = False   # Apakah di tikungan
    corner_name: str = ""        # Nama tikungan jika ada
    
    def to_dict(self):
        return {
            'distance_m': self.distance_m,
            'speed_ms': self.speed_ms,
            'speed_kmh': self.speed_ms * 3.6,
            'duty_cycle_percent': self.duty_cycle * 100,
            'time_s': self.time_s,
            'current_in_a': self.current_in_a,
            'current_motor_a': self.current_motor_a,
            'energy_wh': self.energy_wh,
            'corner_penalty': self.corner_penalty,
            'is_in_corner': self.is_in_corner,
            'corner_name': self.corner_name
        }


@dataclass
class RaceStrategy:
    """Strategi balap lengkap"""
    segments: List[RaceSegment]
    total_distance_m: float = 0.0
    total_time_s: float = 0.0
    total_energy_wh: float = 0.0
    total_corner_penalty: float = 0.0
    average_speed_ms: float = 0.0
    average_efficiency: float = 0.0
    fitness_score: float = 0.0
    corner_violations: int = 0
    
    def calculate_metrics(self):
        """Hitung metrik agregat dari semua segment"""
        self.total_distance_m = sum(s.distance_m for s in self.segments)
        self.total_time_s = sum(s.time_s for s in self.segments)
        self.total_energy_wh = sum(s.energy_wh for s in self.segments)
        self.total_corner_penalty = sum(s.corner_penalty for s in self.segments)
        self.corner_violations = sum(1 for s in self.segments if s.corner_penalty > 0)
        self.average_speed_ms = self.total_distance_m / (self.total_time_s + 0.001)
        self.average_efficiency = self.total_energy_wh / (self.total_distance_m / 1000 + 0.001)
    
    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([s.to_dict() for s in self.segments])
    
    def to_dict(self) -> dict:
        return {
            'segments': [s.to_dict() for s in self.segments],
            'total_distance_m': self.total_distance_m,
            'total_time_s': self.total_time_s,
            'total_energy_wh': self.total_energy_wh,
            'total_corner_penalty': self.total_corner_penalty,
            'corner_violations': self.corner_violations,
            'average_speed_ms': self.average_speed_ms,
            'average_speed_kmh': self.average_speed_ms * 3.6,
            'average_efficiency_wh_km': self.average_efficiency,
            'fitness_score': self.fitness_score
        }


# ==========================================
# 4. RACE STRATEGY OPTIMIZER (DENGAN CORNERING)
# ==========================================

class RaceStrategyOptimizer:
    """
    Genetic Algorithm optimizer untuk strategi balap
    DENGAN CORNERING STRATEGY untuk sirkuit Lusail
    """
    
    def __init__(self, 
                 model_path: str = 'models/saved/otak_telemetri_pinn.pth',
                 data_path: str = 'dataset_telemetry_gabungan_bersih.csv',
                 voltage: float = 60.0,
                 erpm: float = 2000.0,
                 segment_length_m: float = 5.0,
                 total_distance_m: float = 5380.0):  # Lusail full track
        """
        Initialize optimizer
        
        Args:
            model_path: Path ke model PINN (.pth)
            data_path: Path ke dataset (untuk scaler)
            voltage: Tegangan baterai (Volt)
            erpm: RPM motor konstan
            segment_length_m: Panjang setiap segment (meter)
            total_distance_m: Total jarak balap (meter) - default 5.38km (Lusail)
        """
        self.voltage = voltage
        self.erpm = erpm
        self.segment_length = segment_length_m
        self.total_segments = int(total_distance_m / segment_length_m)
        
        # Load track configuration
        self.track = LusailTrack(total_distance_m=total_distance_m)
        
        # Load model PINN
        self.model = self._load_model(model_path)
        
        # Load scaler dari dataset
        self.scaler_X = self._load_scaler(data_path)
        
        logger.info(f"Optimizer initialized: {self.total_segments} segments, {total_distance_m/1000:.2f}km track")
        logger.info(f"Track corners: {len(self.track.corners)} corners detected")
        logger.info(f"Voltage: {voltage}V, ERPM: {erpm}")
        
        # Track info
        self._print_track_info()
    
    def _print_track_info(self):
        """Print informasi sirkuit"""
        print("\n" + "="*60)
        print("🏁 LUSAIL CIRCUIT - CORNERING STRATEGY ACTIVE 🏁")
        print("="*60)
        print(f"Total track distance: {self.track.total_distance/1000:.2f} km")
        print(f"Number of corners: {len(self.track.corners)}")
        print("\nCorner details:")
        print(f"{'Name':<12} {'Distance':<12} {'Apex Speed':<12} {'Radius':<10} {'Type'}")
        print("-"*56)
        for c in self.track.corners:
            corner_type = "Left" if c.is_left else "Right"
            print(f"{c.name:<12} {c.distance_from_start_m:>8.0f}m   {c.apex_speed_ms*3.6:>6.1f}km/h   {c.radius_m:>6.0f}m   {corner_type}")
        print("="*60)
    
    def _load_model(self, model_path: str) -> nn.Module:
        """Load trained PINN model"""
        path = Path(model_path)
        
        if not path.exists():
            logger.error(f"Model not found at {model_path}")
            logger.info("Creating untrained model for demonstration...")
            return TelemetryPINN()
        
        try:
            model = TelemetryPINN()
            checkpoint = torch.load(path, map_location='cpu')
            
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.eval()
            logger.info(f"Model loaded from {model_path}")
            return model
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return TelemetryPINN()
    
    def _load_scaler(self, data_path: str) -> MinMaxScaler:
        """Load dan fit scaler dari dataset"""
        try:
            df = pd.read_csv(data_path)
            
            speed_col = None
            duty_col = None
            voltage_col = None
            erpm_col = None
            
            for col in df.columns:
                if 'speed' in col.lower():
                    speed_col = col
                if 'duty' in col.lower() or 'throttle' in col.lower():
                    duty_col = col
                if 'voltage' in col.lower() or 'volt' in col.lower():
                    voltage_col = col
                if 'erpm' in col.lower() or 'rpm' in col.lower():
                    erpm_col = col
            
            if not all([speed_col, duty_col, voltage_col, erpm_col]):
                dummy_data = np.array([[10, 0.5, 48, 3000], [5, 0.1, 24, 1000], [15, 0.8, 72, 6000]])
                scaler = MinMaxScaler()
                scaler.fit(dummy_data)
                return scaler
            
            X = df[[speed_col, duty_col, voltage_col, erpm_col]].values
            scaler = MinMaxScaler()
            scaler.fit(X)
            logger.info(f"Scaler fitted with {len(X)} samples")
            return scaler
            
        except Exception as e:
            logger.error(f"Error loading scaler: {e}")
            dummy_data = np.array([[10, 0.5, 48, 3000], [5, 0.1, 24, 1000]])
            scaler = MinMaxScaler()
            scaler.fit(dummy_data)
            return scaler
    
    def predict_current(self, speed_ms: float, duty_cycle: float) -> Tuple[float, float]:
        """Prediksi arus baterai dan motor menggunakan model PINN"""
        input_data = np.array([[speed_ms, duty_cycle, self.voltage, self.erpm]])
        input_scaled = self.scaler_X.transform(input_data)
        input_tensor = torch.tensor(input_scaled, dtype=torch.float32)
        
        with torch.no_grad():
            predictions = self.model(input_tensor)
        
        current_in_scaled = predictions[0, 0].item()
        current_motor_scaled = predictions[0, 1].item()
        
        current_in = current_in_scaled * 500
        current_motor = current_motor_scaled * 500
        
        return max(0, current_in), max(0, current_motor)
    
    def evaluate_segment(self, speed_ms: float, duty_cycle: float, distance_m: float) -> Dict[str, float]:
        """
        Evaluasi efisiensi satu segment DENGAN CORNERING PENALTY
        
        Args:
            speed_ms: Kecepatan (m/s)
            duty_cycle: Duty cycle (0-1)
            distance_m: Jarak dari start (meter)
        """
        # Prediksi arus
        current_in, current_motor = self.predict_current(speed_ms, duty_cycle)
        
        # Hitung waktu tempuh segment
        time_s = self.segment_length / (speed_ms + 0.001)
        
        # Hitung energi (Wh)
        power_in_w = self.voltage * current_in
        energy_wh = (power_in_w * time_s) / 3600
        
        # Hitung efisiensi
        efficiency = (current_motor / (current_in + 0.001)) * 100
        
        # ==========================================
        # CORNERING PENALTY (PENTING UNTUK LUSAIL)
        # ==========================================
        corner_penalty = self.track.get_corner_penalty(speed_ms, distance_m, duty_cycle)
        is_in_corner = self.track.is_in_corner(distance_m)
        corner = self.track.get_corner_at_distance(distance_m)
        corner_name = corner.name if corner else ""
        
        return {
            'time_s': time_s,
            'current_in_a': current_in,
            'current_motor_a': current_motor,
            'energy_wh': energy_wh,
            'efficiency_percent': min(100, max(0, efficiency)),
            'corner_penalty': corner_penalty,
            'is_in_corner': is_in_corner,
            'corner_name': corner_name
        }
    
    def create_random_strategy(self) -> RaceStrategy:
        """Buat strategi acak DENGAN MEMPERHATIKAN TIKUNGAN"""
        segments = []
        
        for i in range(self.total_segments):
            distance = (i + 1) * self.segment_length
            is_in_corner = self.track.is_in_corner(distance)
            
            if is_in_corner:
                # Di tikungan: kecepatan lebih rendah, throttle minimal
                corner = self.track.get_corner_at_distance(distance)
                if corner:
                    # Speed antara entry dan apex
                    speed_ms = random.uniform(corner.apex_speed_ms, corner.entry_speed_ms)
                    # Throttle kecil di tikungan (0-15%)
                    duty_cycle = random.uniform(0.0, 0.15)
                else:
                    speed_ms = random.uniform(4.0, 8.0)
                    duty_cycle = random.uniform(0.0, 0.15)
            else:
                # Di straight: kecepatan lebih tinggi, throttle bisa besar
                speed_ms = random.uniform(8.0, 18.0)
                duty_cycle = random.uniform(0.2, 0.6)
            
            evaluation = self.evaluate_segment(speed_ms, duty_cycle, distance)
            
            segment = RaceSegment(
                distance_m=distance,
                speed_ms=speed_ms,
                duty_cycle=duty_cycle,
                time_s=evaluation['time_s'],
                current_in_a=evaluation['current_in_a'],
                current_motor_a=evaluation['current_motor_a'],
                energy_wh=evaluation['energy_wh'],
                corner_penalty=evaluation['corner_penalty'],
                is_in_corner=evaluation['is_in_corner'],
                corner_name=evaluation['corner_name']
            )
            segments.append(segment)
        
        strategy = RaceStrategy(segments=segments)
        strategy.calculate_metrics()
        
        return strategy
    
    def calculate_fitness(self, strategy: RaceStrategy, 
                         max_time_s: float = 600.0,  # 10 menit untuk 5.38km
                         energy_weight: float = 0.6,
                         time_weight: float = 0.2,
                         corner_weight: float = 0.2) -> float:
        """
        Hitung fitness score DENGAN CORNERING PENALTY
        
        Args:
            strategy: RaceStrategy object
            max_time_s: Batas maksimal waktu (detik)
            energy_weight: Bobot untuk konsumsi energi
            time_weight: Bobot untuk waktu tempuh
            corner_weight: Bobot untuk pinalti tikungan
        """
        # Normalized energy (Wh/km)
        energy_per_km = strategy.total_energy_wh / (strategy.total_distance_m / 1000 + 0.001)
        
        # Time penalty jika terlalu lambat
        time_penalty = 0
        if strategy.total_time_s > max_time_s:
            time_penalty = (strategy.total_time_s - max_time_s) * 50
        
        # Corner penalty (dari strategi)
        corner_penalty = strategy.total_corner_penalty
        
        # Corner violation penalty (terlalu banyak melanggar)
        violation_penalty = strategy.corner_violations * 10
        
        # Fitness score (lower is better)
        fitness = (
            energy_weight * energy_per_km +
            time_weight * strategy.total_time_s +
            corner_weight * (corner_penalty + violation_penalty) +
            time_penalty
        )
        
        strategy.fitness_score = fitness
        return fitness
    
    def crossover(self, parent1: RaceStrategy, parent2: RaceStrategy) -> Tuple[RaceStrategy, RaceStrategy]:
        """Crossover dua strategi (one-point crossover)"""
        crossover_point = random.randint(1, self.total_segments - 2)
        
        child1_segments = parent1.segments[:crossover_point] + parent2.segments[crossover_point:]
        child2_segments = parent2.segments[:crossover_point] + parent1.segments[crossover_point:]
        
        child1 = RaceStrategy(segments=child1_segments)
        child2 = RaceStrategy(segments=child2_segments)
        
        child1.calculate_metrics()
        child2.calculate_metrics()
        
        return child1, child2
    
    def mutate(self, strategy: RaceStrategy, mutation_rate: float = 0.15) -> RaceStrategy:
        """
        Mutasi strategi DENGAN MEMPERHATIKAN TIKUNGAN
        """
        mutated_segments = []
        
        for i, segment in enumerate(strategy.segments):
            distance = segment.distance_m
            is_in_corner = self.track.is_in_corner(distance)
            
            if random.random() < mutation_rate:
                if is_in_corner:
                    # Mutasi di tikungan
                    corner = self.track.get_corner_at_distance(distance)
                    if corner:
                        new_speed = segment.speed_ms + random.uniform(-1.5, 1.5)
                        new_speed = max(corner.apex_speed_ms - 1, min(corner.entry_speed_ms + 1, new_speed))
                        new_duty = segment.duty_cycle + random.uniform(-0.05, 0.05)
                        new_duty = max(0.0, min(0.2, new_duty))
                    else:
                        new_speed = segment.speed_ms + random.uniform(-1.0, 1.0)
                        new_speed = max(3.0, min(10.0, new_speed))
                        new_duty = segment.duty_cycle + random.uniform(-0.03, 0.03)
                        new_duty = max(0.0, min(0.2, new_duty))
                else:
                    # Mutasi di straight
                    new_speed = segment.speed_ms + random.uniform(-2.0, 2.0)
                    new_speed = max(6.0, min(20.0, new_speed))
                    new_duty = segment.duty_cycle + random.uniform(-0.1, 0.1)
                    new_duty = max(0.1, min(0.7, new_duty))
                
                evaluation = self.evaluate_segment(new_speed, new_duty, distance)
                
                new_segment = RaceSegment(
                    distance_m=segment.distance_m,
                    speed_ms=new_speed,
                    duty_cycle=new_duty,
                    time_s=evaluation['time_s'],
                    current_in_a=evaluation['current_in_a'],
                    current_motor_a=evaluation['current_motor_a'],
                    energy_wh=evaluation['energy_wh'],
                    corner_penalty=evaluation['corner_penalty'],
                    is_in_corner=evaluation['is_in_corner'],
                    corner_name=evaluation['corner_name']
                )
                mutated_segments.append(new_segment)
            else:
                mutated_segments.append(segment)
        
        mutated_strategy = RaceStrategy(segments=mutated_segments)
        mutated_strategy.calculate_metrics()
        
        return mutated_strategy
    
    def optimize(self,
                population_size: int = 100,
                generations: int = 50,
                elite_size: int = 15,
                mutation_rate: float = 0.15,
                max_time_s: float = 600.0) -> RaceStrategy:
        """
        Jalankan genetic algorithm optimization DENGAN CORNERING
        """
        logger.info("=" * 60)
        logger.info("Starting Race Strategy Optimization WITH CORNERING")
        logger.info(f"Population: {population_size}, Generations: {generations}")
        logger.info(f"Track: {self.total_segments * self.segment_length/1000:.2f}km, {self.total_segments} segments")
        logger.info("=" * 60)
        
        # Inisialisasi populasi
        population = [self.create_random_strategy() for _ in range(population_size)]
        
        best_fitness_history = []
        avg_fitness_history = []
        best_energy_history = []
        best_time_history = []
        
        for generation in range(generations):
            fitness_scores = []
            for strategy in population:
                fitness = self.calculate_fitness(strategy, max_time_s)
                fitness_scores.append((fitness, strategy))
            
            fitness_scores.sort(key=lambda x: x[0])
            
            best_fitness = fitness_scores[0][0]
            avg_fitness = np.mean([f[0] for f in fitness_scores])
            best_energy = fitness_scores[0][1].total_energy_wh
            best_time = fitness_scores[0][1].total_time_s
            
            best_fitness_history.append(best_fitness)
            avg_fitness_history.append(avg_fitness)
            best_energy_history.append(best_energy)
            best_time_history.append(best_time)
            
            if (generation + 1) % 5 == 0 or generation == 0:
                best_strategy = fitness_scores[0][1]
                logger.info(f"Gen {generation+1:3d} | Best: {best_fitness:.2f} | Time: {best_time:.1f}s | "
                          f"Energy: {best_energy:.1f}Wh | Violations: {best_strategy.corner_violations}")
            
            elite = [strat for _, strat in fitness_scores[:elite_size]]
            
            new_population = elite.copy()
            
            while len(new_population) < population_size:
                parent1 = random.choice(elite)
                parent2 = random.choice(elite)
                child1, child2 = self.crossover(parent1, parent2)
                new_population.append(self.mutate(child1, mutation_rate))
                
                if len(new_population) < population_size:
                    new_population.append(self.mutate(child2, mutation_rate))
            
            population = new_population
        
        final_fitness_scores = [self.calculate_fitness(s, max_time_s) for s in population]
        best_idx = np.argmin(final_fitness_scores)
        best_strategy = population[best_idx]
        
        logger.info("=" * 60)
        logger.info("Optimization Complete!")
        logger.info(f"Best Strategy - Time: {best_strategy.total_time_s:.1f}s "
                   f"({best_strategy.total_time_s/60:.1f}min)")
        logger.info(f"Energy: {best_strategy.total_energy_wh:.1f}Wh")
        logger.info(f"Corner Violations: {best_strategy.corner_violations}")
        logger.info(f"Avg Speed: {best_strategy.average_speed_ms * 3.6:.1f}km/h")
        logger.info("=" * 60)
        
        self.best_fitness_history = best_fitness_history
        self.avg_fitness_history = avg_fitness_history
        self.best_energy_history = best_energy_history
        self.best_time_history = best_time_history
        
        return best_strategy
    
    def plot_optimization_history(self, save_path: str = 'reports/figures/ga_convergence.png'):
        """Plot convergence history dengan cornering metrics"""
        if not hasattr(self, 'best_fitness_history'):
            logger.warning("No optimization history found")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Fitness
        axes[0, 0].plot(self.best_fitness_history, label='Best Fitness', linewidth=2, color='green')
        axes[0, 0].plot(self.avg_fitness_history, label='Average Fitness', linewidth=2, color='orange', alpha=0.7)
        axes[0, 0].set_xlabel('Generation')
        axes[0, 0].set_ylabel('Fitness Score')
        axes[0, 0].set_title('GA Convergence')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Energy vs Time (Pareto)
        axes[0, 1].plot(self.best_time_history, self.best_energy_history, 'o-', linewidth=2, markersize=4, color='blue')
        axes[0, 1].set_xlabel('Total Time (seconds)')
        axes[0, 1].set_ylabel('Total Energy (Wh)')
        axes[0, 1].set_title('Pareto Front: Time vs Energy')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Energy Evolution
        axes[1, 0].plot(self.best_energy_history, linewidth=2, color='red')
        axes[1, 0].set_xlabel('Generation')
        axes[1, 0].set_ylabel('Energy (Wh)')
        axes[1, 0].set_title('Energy Consumption Evolution')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Time Evolution
        axes[1, 1].plot(self.best_time_history, linewidth=2, color='purple')
        axes[1, 1].set_xlabel('Generation')
        axes[1, 1].set_ylabel('Time (seconds)')
        axes[1, 1].set_title('Lap Time Evolution')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Plot saved to {save_path}")
    
    def plot_strategy(self, strategy: RaceStrategy, save_path: str = 'reports/figures/best_strategy.png'):
        """Visualisasi strategi terbaik DENGAN CORNERING"""
        df = strategy.to_dataframe()
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Speed profile with corner marking
        distances = df.index * self.segment_length
        axes[0, 0].plot(distances, df['speed_kmh'], 'b-', linewidth=2, label='Speed')
        
        # Mark corners
        for corner in self.track.corners:
            axes[0, 0].axvspan(corner.distance_from_start_m - corner.length_m/2,
                              corner.distance_from_start_m + corner.length_m/2,
                              alpha=0.2, color='red')
            axes[0, 0].text(corner.distance_from_start_m, df['speed_kmh'].max() * 0.9,
                           corner.name, rotation=90, fontsize=8)
        
        axes[0, 0].set_xlabel('Distance (m)')
        axes[0, 0].set_ylabel('Speed (km/h)')
        axes[0, 0].set_title('Speed Profile with Corners')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # Duty cycle
        axes[0, 1].plot(distances, df['duty_cycle_percent'], 'r-', linewidth=2)
        axes[0, 1].set_xlabel('Distance (m)')
        axes[0, 1].set_ylabel('Duty Cycle (%)')
        axes[0, 1].set_title('Throttle/Duty Cycle')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Current draw
        axes[1, 0].plot(distances, df['current_in_a'], 'g-', linewidth=2, label='Battery Current')
        axes[1, 0].plot(distances, df['current_motor_a'], 'm-', linewidth=2, label='Motor Current')
        axes[1, 0].set_xlabel('Distance (m)')
        axes[1, 0].set_ylabel('Current (A)')
        axes[1, 0].set_title('Current Draw')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Energy consumption cumulative
        axes[1, 1].plot(distances, np.cumsum(df['energy_wh']), 'purple', linewidth=2)
        axes[1, 1].set_xlabel('Distance (m)')
        axes[1, 1].set_ylabel('Cumulative Energy (Wh)')
        axes[1, 1].set_title('Energy Consumption')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(f'Optimal Race Strategy - {strategy.total_distance_m/1000:.2f}km Lusail Circuit', fontsize=14)
        plt.tight_layout()
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Strategy plot saved to {save_path}")
    
    def print_strategy(self, strategy: RaceStrategy):
        """Print strategi dalam format tabel dengan info corner"""
        print("\n" + "=" * 90)
        print("🏁 OPTIMAL RACE STRATEGY FOR LUSAIL CIRCUIT 🏁")
        print("=" * 90)
        print(f"{'Dist(m)':<8} {'Speed(km/h)':<12} {'Throttle%':<10} {'Time(s)':<8} {'Current(A)':<10} {'Energy(Wh)':<10} {'Corner':<12}")
        print("-" * 90)
        
        cumulative_energy = 0
        for i, segment in enumerate(strategy.segments):
            cumulative_energy += segment.energy_wh
            distance = (i + 1) * self.segment_length
            corner_info = f"{segment.corner_name}" if segment.is_in_corner else "-"
            
            print(f"{distance:<8.0f} {segment.speed_ms * 3.6:<12.1f} "
                  f"{segment.duty_cycle * 100:<10.1f} {segment.time_s:<8.2f} "
                  f"{segment.current_in_a:<10.1f} {cumulative_energy:<10.2f} {corner_info:<12}")
        
        print("-" * 90)
        print(f"\n📊 SUMMARY:")
        print(f"   Total Distance: {strategy.total_distance_m/1000:.2f} km")
        print(f"   Total Time: {strategy.total_time_s:.2f} seconds ({strategy.total_time_s/60:.1f} minutes)")
        print(f"   Total Energy: {strategy.total_energy_wh:.2f} Wh")
        print(f"   Average Speed: {strategy.average_speed_ms * 3.6:.1f} km/h")
        print(f"   Average Efficiency: {strategy.average_efficiency:.1f} Wh/km")
        print(f"   Corner Violations: {strategy.corner_violations}")
        print(f"   Total Corner Penalty: {strategy.total_corner_penalty:.1f}")
        print("=" * 90)


# ==========================================
# 5. MAIN FUNCTION
# ==========================================

def main():
    """Main execution"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Race Strategy Optimization with Cornering')
    parser.add_argument('--model', type=str, default='models/saved/otak_telemetri_pinn.pth',
                       help='Path to PINN model')
    parser.add_argument('--data', type=str, default='data/processed/dataset_telemetry_gabungan_bersih.csv',
                       help='Path to dataset')
    parser.add_argument('--population', type=int, default=100, help='Population size')
    parser.add_argument('--generations', type=int, default=50, help='Number of generations')
    parser.add_argument('--distance', type=float, default=5380.0, help='Track distance (meters) - Lusail: 5380m')
    parser.add_argument('--voltage', type=float, default=60.0, help='Battery voltage (V)')
    parser.add_argument('--erpm', type=float, default=2000.0, help='Motor ERPM')
    parser.add_argument('--plot-track', action='store_true', help='Plot track map only')
    
    args = parser.parse_args()
    
    # Create directories
    Path('models/saved').mkdir(parents=True, exist_ok=True)
    Path('reports/figures').mkdir(parents=True, exist_ok=True)
    Path('logs').mkdir(parents=True, exist_ok=True)
    
    # If only plot track
    if args.plot_track:
        track = LusailTrack(total_distance_m=args.distance)
        track.plot_track_map()
        return
    
    # Initialize optimizer
    optimizer = RaceStrategyOptimizer(
        model_path=args.model,
        data_path=args.data,
        voltage=args.voltage,
        erpm=args.erpm,
        total_distance_m= 100,
    )
    
    # Run optimization
    best_strategy = optimizer.optimize(
        population_size=args.population,
        generations=args.generations,
        elite_size=max(15, int(args.population * 0.15)),
        mutation_rate=0.15,
        max_time_s=args.distance / 5.0 * 3.6  # Estimasi waktu max
    )
    
    # Display results
    optimizer.print_strategy(best_strategy)
    
    # Plot results
    optimizer.plot_optimization_history()
    optimizer.plot_strategy(best_strategy)
    
    # Plot track map
    optimizer.track.plot_track_map()
    
    # Save strategy to CSV
    df = best_strategy.to_dataframe()
    df.to_csv('reports/best_strategy_lusail.csv', index=False)
    logger.info("Strategy saved to reports/best_strategy_lusail.csv")
    
    # Save as JSON
    with open('reports/best_strategy_lusail.json', 'w') as f:
        json.dump(best_strategy.to_dict(), f, indent=2)
    logger.info("Strategy saved to reports/best_strategy_lusail.json")
    
    return best_strategy


if __name__ == "__main__":
    main()