"""
Physics-Informed Neural Network (PINN) Architecture untuk Telemetri Kendaraan
KHUSUS UNTUK: Shell Eco Marathon (mobil hemat energi) dengan data VESC

Output predictions:
- current_in (A) - arus dari baterai
- current_motor (A) - arus ke motor  
- motor_efficiency (%) - efisiensi motor
- battery_loss (W) - losses baterai (I²R)
- energy_consumption (Wh/km) - konsumsi energi per kilometer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional, List



class PhysicsLayer(nn.Module):
    """Layer khusus untuk constraint fisika - Dioptimasi untuk mobil hemat energi"""
    
    def __init__(self, 
                 dt: float = 0.1, 
                 mass_kg: float = 180.0,      # Mobil SEM: ~150-200 kg
                 frontal_area_m2: float = 0.9, # Mobil SEM: frontal area kecil
                 drag_coefficient: float = 0.18, # Cd rendah untuk efisiensi
                 rolling_resistance: float = 0.006): # Crr ban hemat energi
        super().__init__()
        self.dt = dt
        self.mass_kg = mass_kg
        self.frontal_area = frontal_area_m2
        self.cd = drag_coefficient
        self.crr = rolling_resistance
        
        self.register_buffer('g', torch.tensor(9.81))
        self.register_buffer('rho_air', torch.tensor(1.225))  # kg/m³
        
    def forward(self, 
                speed: torch.Tensor, 
                duty_cycle: torch.Tensor,
                voltage: torch.Tensor,
                temp_motor: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Menghitung constraint fisika untuk mobil hemat energi
        
        Args:
            speed: kecepatan (m/s)
            duty_cycle: duty cycle (0-1) dari throttle
            voltage: tegangan baterai (V)
            temp_motor: suhu motor (opsional, °C)
        """
        # ==========================================
        # 1. AERODYNAMIC DRAG (hambatan angin)
        # ==========================================
        # Penting di straight, terutama di Lusail yang panas (rho_air lebih rendah)
        drag_force = 0.5 * self.rho_air * self.cd * self.frontal_area * speed**2
        
        # ==========================================
        # 2. ROLLING RESISTANCE (hambatan ban)
        # ==========================================
        # Dominan di kecepatan rendah (tikungan, start-stop)
        rolling_force = self.crr * self.mass_kg * self.g
        
        # ==========================================
        # 3. GAYA DARI MOTOR (traction force)
        # ==========================================
        # Dari VESC: daya motor ≈ voltage * current_motor * duty_cycle
        max_voltage = 60.0  # Asumsi baterai 60V nominal
        max_current = 100.0  # Asumsi max current 100A
        max_power_watt = max_voltage * max_current  # 6000W untuk mobil SEM
        
        # Traction force = Power / speed (dengan batasan)
        traction_force = (max_power_watt * duty_cycle) / (speed + 0.5)  # +0.5 untuk stabilitas
        
        # ==========================================
        # 4. NET FORCE & ACCELERATION
        # ==========================================
        net_force = traction_force - drag_force - rolling_force
        physics_acceleration = net_force / self.mass_kg
        
        # ==========================================
        # 5. ENERGY CONSERVATION
        # ==========================================
        # Power balance: Power_in = Power_out + Losses
        power_in_electrical = voltage * traction_force * speed / max_power_watt  # Pendekatan
        power_out_mechanical = traction_force * speed
        power_loss = power_in_electrical - power_out_mechanical
        
        # ==========================================
        # 6. EFISIENSI MOTOR (empirical model)
        # ==========================================
        # Efisiensi motor tergantung RPM dan torque
        # Model sederhana: efisiensi puncak di 80-90% duty cycle
        if temp_motor is not None:
            # Suhu mempengaruhi efisiensi (panas → losses lebih besar)
            temp_factor = torch.clamp(1.0 - (temp_motor - 25.0) * 0.005, 0.85, 1.0)
        else:
            temp_factor = 1.0
        
        motor_efficiency_estimate = 0.85 * torch.sin(duty_cycle * np.pi) * temp_factor
        motor_efficiency_estimate = torch.clamp(motor_efficiency_estimate, 0.70, 0.94)
        
        # ==========================================
        # 7. BATTERY LOSSES (I²R)
        # ==========================================
        # Internal resistance battery ≈ 0.02-0.05 ohm
        r_battery = 0.035
        # Perkiraan current dari power
        estimated_current = power_in_electrical / (voltage + 0.1)
        battery_loss = (estimated_current ** 2) * r_battery
        
        return {
            'drag_force': drag_force,
            'rolling_force': rolling_force,
            'traction_force': traction_force,
            'net_force': net_force,
            'physics_acceleration': physics_acceleration,
            'motor_efficiency_estimate': motor_efficiency_estimate,
            'battery_loss_estimate': battery_loss,
            'power_loss': power_loss,
            'power_in': power_in_electrical,
            'power_out': power_out_mechanical
        }


class ResidualBlock(nn.Module):
    """Residual block untuk deeper network"""
    
    def __init__(self, dim: int, dropout_rate: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.bn1 = nn.BatchNorm1d(dim)
        self.bn2 = nn.BatchNorm1d(dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.gelu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.bn2(self.fc2(x))
        x = self.dropout(x)
        return F.gelu(x + residual)


class PINNArchitecture(nn.Module):
    """
    Physics-Informed Neural Network untuk prediksi telemetri kendaraan
    DIOPTIMASI UNTUK: Shell Eco Marathon dengan data VESC
    """
    
    def __init__(self,
                 input_dim: int = 6,          # speed, duty, voltage, erpm, temp_motor, temp_battery
                 hidden_dims: List[int] = [64, 128, 64],  # Lebih kecil untuk inference cepat
                 output_dim: int = 5,         # current_in, current_motor, efficiency, battery_loss, energy_cons
                 activation: str = 'gelu',
                 dropout_rate: float = 0.1,
                 use_batch_norm: bool = True,
                 use_residual: bool = True,
                 dt: float = 0.1,
                 mass_kg: float = 180.0,
                 frontal_area_m2: float = 0.9,
                 drag_coefficient: float = 0.18,
                 rolling_resistance: float = 0.006):
        """
        Args:
            input_dim: 6 fitur input (speed, duty_cycle, voltage, erpm, temp_motor, temp_battery)
            hidden_dims: List dimensi hidden layers (lebih kecil untuk inference cepat di Jetson/RPi)
            output_dim: 5 output prediksi
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_residual = use_residual
        self.dt = dt
        
        # Pilih activation function
        self.activation = self._get_activation(activation)
        
        # Input layer
        layers = []
        prev_dim = input_dim
        
        # Hidden layers
        for i, dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(dim))
            layers.append(self.activation)
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = dim
        
        self.hidden_layers = nn.Sequential(*layers)
        
        # Residual blocks (optional)
        if use_residual:
            self.res_blocks = nn.ModuleList([
                ResidualBlock(hidden_dims[-1], dropout_rate) 
                for _ in range(2)
            ])
        
        # Output layer (5 outputs)
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dims[-1], hidden_dims[-1] // 2),
            self.activation,
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[-1] // 2, output_dim)
        )
        
        # Physics layer dengan parameter mobil SEM
        self.physics_layer = PhysicsLayer(
            dt=dt, 
            mass_kg=mass_kg,
            frontal_area_m2=frontal_area_m2,
            drag_coefficient=drag_coefficient,
            rolling_resistance=rolling_resistance
        )
        
        # Physics constraint weights (learnable)
        self.physics_weights = nn.Parameter(torch.tensor([0.3, 0.2, 0.2, 0.15, 0.15]))
        
        # Initialize weights
        self._initialize_weights()
        
    def _get_activation(self, activation: str):
        """Helper untuk mendapatkan activation function"""
        activations = {
            'relu': nn.ReLU(),
            'gelu': nn.GELU(),
            'tanh': nn.Tanh(),
            'silu': nn.SiLU(),
            'leaky_relu': nn.LeakyReLU(0.1)
        }
        return activations.get(activation, nn.GELU())
    
    def _initialize_weights(self):
        """Xavier initialization untuk training stability"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, 
                x: torch.Tensor, 
                return_physics: bool = False,
                return_features: bool = False) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Forward pass
        
        Args:
            x: Input tensor [batch_size, input_dim]
               Kolom: [speed, duty_cycle, voltage, erpm, temp_motor, temp_battery]
            return_physics: Return physics constraints
            return_features: Return hidden features
        """
        # Ekstrak input untuk physics layer
        speed = x[:, 0:1]
        duty_cycle = x[:, 1:2]
        voltage = x[:, 2:3]
        
        # Suhu (opsional, jika tersedia)
        if x.shape[1] >= 5:
            temp_motor = x[:, 4:5] if x.shape[1] > 4 else None
        else:
            temp_motor = None
        
        # Forward melalui hidden layers
        features = self.hidden_layers(x)
        
        # Residual blocks
        if self.use_residual:
            for res_block in self.res_blocks:
                features = res_block(features)
        
        # Output predictions
        predictions = self.output_layer(features)
        
        # Physics constraints
        physics_dict = None
        if return_physics:
            physics_dict = self.physics_layer(speed, duty_cycle, voltage, temp_motor)
        
        # Return sesuai kebutuhan
        if return_physics and return_features:
            return predictions, physics_dict, features
        elif return_physics:
            return predictions, physics_dict
        elif return_features:
            return predictions, features
        
        return predictions
    
    def physics_loss(self, 
                 x: torch.Tensor, 
                 predictions: torch.Tensor) -> torch.Tensor:
        # ==========================================
        # EKSTRAKSI INPUT
        # ==========================================
        
        speed = x[:, 0:1]           # Kecepatan (m/s)
        duty_cycle = x[:, 1:2]      # Duty cycle (0-1)
        voltage = x[:, 2:3]         # Tegangan baterai (V)

        # Jika ada suhu, bisa ditambahkan nanti
        # ==========================================
        # EKSTRAKSI PREDIKSI (5 outputs)
        # ==========================================
        pred_current_in = predictions[:, 0:1]      # Arus baterai (A)
        pred_current_motor = predictions[:, 1:2]   # Arus motor (A)
        pred_efficiency = predictions[:, 2:3] / 100.0  # Efisiensi (0-1)
        pred_battery_loss = predictions[:, 3:4]    # Losses baterai (W)
        pred_energy_cons = predictions[:, 4:5]     # Konsumsi energi (Wh/km)
        
        # ==========================================
        # PARAMETER FISIKA (UNTUK SHELL ECO MARATHON)
        # ==========================================
        
        # --- Parameter Kendaraan (mobil hemat energi) ---
        mass_kg = 180.0                    # Massa total (kg) - ringan!
        gravity = 9.81                    # Gravitasi (m/s²)
        
        # --- Rolling Resistance (hambatan ban) ---
        # Crr untuk ban hemat energi: 0.005 - 0.008
        # Di Lusail (aspal mulus), Crr bisa lebih kecil
        crr = 0.006                       # Coefficient of rolling resistance
        
        # --- Aerodynamic Drag (hambatan angin) ---
        # Di Lusail: suhu 30-40°C, density udara lebih rendah
        rho_air = 1.165                   # Density udara di 35°C (kg/m³)
        cd = 0.18                         # Drag coefficient (mobil aerodinamis)
        frontal_area = 0.9                # Frontal area (m²) - mobil kecil
        
        # --- Losses Listrik ---
        r_motor = 0.07                    # Resistance motor (ohm)
        r_battery = 0.035                 # Internal resistance baterai (ohm)
        
        # ==========================================
        # 1. ROLLING RESISTANCE (Hambatan Ban)
        # ==========================================
        # Rumus: F_rolling = Crr × m × g
        # Daya: P_rolling = F_rolling × v
        rolling_force = crr * mass_kg * gravity
        rolling_power = rolling_force * speed
        
        # ==========================================
        # 2. AERODYNAMIC DRAG (Hambatan Angin)
        # ==========================================
        # Rumus: F_drag = 0.5 × ρ × Cd × A × v²
        # Daya: P_drag = F_drag × v = 0.5 × ρ × Cd × A × v³
        drag_force = 0.5 * rho_air * cd * frontal_area * (speed ** 2)
        drag_power = drag_force * speed
        
        # ==========================================
        # 3. MOTOR COPPER LOSSES (I²R Motor)
        # ==========================================
        # Losses tembaga di motor: P_motor_loss = I_motor² × R_motor
        motor_loss = (pred_current_motor ** 2) * r_motor
        
        # ==========================================
        # 4. BATTERY INTERNAL LOSSES (I²R Baterai)
        # ==========================================
        # Losses internal baterai: P_battery_loss = I_baterai² × R_baterai
        battery_internal_loss = (pred_current_in ** 2) * r_battery
        
        # ==========================================
        # 5. POWER BALANCE (Hukum Kekekalan Energi)
        # ==========================================
        # Power In (dari baterai)
        power_in = voltage * pred_current_in
        
        # Power Out (ke roda)
        # Gaya traksi = daya motor / kecepatan
        # Daya motor = power_in - motor_loss - battery_loss (perkiraan)
        power_to_motor = power_in - motor_loss - battery_internal_loss
        traction_force = power_to_motor / (speed + 0.5)  # +0.5 untuk menghindari division by zero
        power_out = traction_force * speed
        
        # Total losses
        total_losses = rolling_power + drag_power + motor_loss + battery_internal_loss
        
        # Power balance error (harusnya power_in ≈ power_out + total_losses)
        power_balance_error = F.mse_loss(power_in, power_out + total_losses)
        
        # ==========================================
        # 6. EFFICIENCY CONSISTENCY CHECK
        # ==========================================
        # Efisiensi dari prediksi model
        efficiency_from_model = pred_efficiency
        
        # Efisiensi dari perhitungan fisika
        efficiency_from_physics = power_out / (power_in + 0.001)
        efficiency_physics_error = F.mse_loss(efficiency_from_model, efficiency_from_physics)
        
        # ==========================================
        # 7. ENERGY CONSUMPTION CONSISTENCY
        # ==========================================
        # Energy consumption (Wh/km) = Power (W) / Speed (km/h)
        speed_kmh = speed * 3.6 + 1e-8
        expected_energy_cons = power_in / (speed_kmh + 1e-8)
        energy_cons_error = F.mse_loss(pred_energy_cons, expected_energy_cons)
        
        # ==========================================
        # 8. PEMBATASAN FISIK (PHYSICAL CONSTRAINTS)
        # ==========================================
        # a. Arus tidak boleh negatif
        current_negative_penalty = torch.relu(-pred_current_in) + torch.relu(-pred_current_motor)
        
        # b. Efisiensi tidak boleh > 100% atau < 0%
        efficiency_penalty = torch.relu(pred_efficiency - 1.0) + torch.relu(-pred_efficiency)
        
        # c. Kecepatan tidak boleh terlalu tinggi (max 80 km/h untuk SEM)
        max_speed = 22.2  # 80 km/h dalam m/s
        speed_penalty = torch.relu(speed - max_speed)
        
        # d. Motor loss & battery loss tidak boleh negatif
        loss_penalty = torch.relu(-motor_loss) + torch.relu(-battery_internal_loss)
        
        # ==========================================
        # GABUNGKAN SEMUA LOSS
        # ==========================================
        
        # Bobot untuk setiap komponen (bisa di-tuning)
        w_power_balance = 0.4
        w_efficiency = 0.2
        w_energy_cons = 0.15
        w_constraints = 0.15
        w_losses = 0.1
        
        total_physics_loss = (
            w_power_balance * power_balance_error +
            w_efficiency * efficiency_physics_error +
            w_energy_cons * energy_cons_error +
            w_constraints * (current_negative_penalty.mean() + 
                             efficiency_penalty.mean() + 
                             speed_penalty.mean() +
                             loss_penalty.mean()) +
            w_losses * (F.mse_loss(pred_battery_loss, battery_internal_loss))
        )
        
        # Simpan komponen untuk logging (opsional)
        self.last_physics_components = {
            'power_balance_error': power_balance_error.item(),
            'efficiency_error': efficiency_physics_error.item(),
            'energy_cons_error': energy_cons_error.item(),
            'rolling_power': rolling_power.mean().item(),
            'drag_power': drag_power.mean().item(),
            'motor_loss': motor_loss.mean().item(),
            'battery_loss': battery_internal_loss.mean().item()
        }
        
        return total_physics_loss

# Utility functions
def count_parameters(model: nn.Module) -> int:
    """Hitung jumlah parameter trainable"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_pinn_model(config: dict) -> PINNArchitecture:
    """
    Factory function untuk membuat PINN model dari config
    """
    pinn_config = config.get('pinn', {})
    architecture_config = pinn_config.get('architecture', {})
    vehicle_config = pinn_config.get('vehicle', {})
    
    model = PINNArchitecture(
        input_dim=architecture_config.get('input_dim', 6),
        hidden_dims=architecture_config.get('hidden_layers', [64, 128, 64]),
        output_dim=architecture_config.get('output_dim', 5),
        activation=architecture_config.get('activation', 'gelu'),
        dropout_rate=architecture_config.get('dropout_rate', 0.1),
        use_batch_norm=architecture_config.get('use_batch_norm', True),
        use_residual=True,
        dt=config.get('simulation', {}).get('dt', 0.1),
        mass_kg=vehicle_config.get('mass_kg', 180.0),
        frontal_area_m2=vehicle_config.get('frontal_area_m2', 0.9),
        drag_coefficient=vehicle_config.get('drag_coefficient', 0.18),
        rolling_resistance=vehicle_config.get('rolling_resistance', 0.006)
    )
    
    return model

class SimplePINN(nn.Module):
    """Simple PINN model (fallback untuk testing)"""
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
    
# Example usage
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model untuk mobil SEM
    model = PINNArchitecture(
        input_dim=6,      # speed, duty, voltage, erpm, temp_motor, temp_battery
        hidden_dims=[64, 128, 64],
        output_dim=5,     # current_in, current_motor, efficiency, battery_loss, energy_cons
        mass_kg=180.0,    # Mobil SEM ringan
        frontal_area_m2=0.9,
        drag_coefficient=0.18,
        rolling_resistance=0.006
    ).to(device)
    
    print(f"✅ Model PINN untuk Shell Eco Marathon")
    print(f"   Total parameters: {count_parameters(model):,}")
    print(f"   Input dim: {model.input_dim}")
    print(f"   Output dim: {model.output_dim}")
    
    # Test forward pass
    batch_size = 32
    # [speed, duty, voltage, erpm, temp_motor, temp_battery]
    x = torch.randn(batch_size, 6).to(device)
    
    predictions = model(x)
    print(f"\n📊 Output predictions shape: {predictions.shape}")
    print(f"   [0] current_in (A)")
    print(f"   [1] current_motor (A)")
    print(f"   [2] motor_efficiency (%)")
    print(f"   [3] battery_loss (W)")
    print(f"   [4] energy_consumption (Wh/km)")
    
    # Test physics loss
    physics_loss = model.physics_loss(x, predictions)
    print(f"\n📐 Physics loss: {physics_loss.item():.4f}")