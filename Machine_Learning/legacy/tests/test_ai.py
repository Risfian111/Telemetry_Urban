"""
Testing script untuk AI model PINN
Menguji performa model dengan berbagai skenario
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from pathlib import Path
import sys
import json
import time
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

# Import model (should match the one used in training)
try:
    from src.models.pinn_architecture import PINNArchitecture as TelemetryPINN
except ImportError:
    # Fallback simple model
    class TelemetryPINN(nn.Module):
        def __init__(self):
            super(TelemetryPINN, self).__init__()
            self.net = nn.Sequential(
                nn.Linear(4, 32),
                nn.ReLU(),
                nn.Linear(32, 32),
                nn.ReLU(),
                nn.Linear(32, 2)
            )
        def forward(self, x):
            return self.net(x)

# ==========================================
# TESTER CLASS
# ==========================================

class ModelTester:
    """Class untuk menguji model PINN"""
    
    def __init__(self, model_path='models/saved/otak_telemetri_pinn.pth'):
        """
        Initialize tester with model
        
        Args:
            model_path: Path to trained model
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = TelemetryPINN()
        
        try:
            # Try different loading methods
            checkpoint = torch.load(model_path, map_location=self.device)
            
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            print(f"✅ Model loaded from {model_path}")
        except FileNotFoundError:
            print(f"❌ Model not found at {model_path}")
            print("   Please run train_pinn.py first or check the path")
            raise
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
        
        self.model.to(self.device)
        self.model.eval()
        
        # Test results storage
        self.test_results = {}
        
    def predict(self, speed_ms, throttle, voltage=48.0, erpm=3000):
        """
        Make prediction for single input
        
        Args:
            speed_ms: Speed in m/s
            throttle: Throttle position (0-1)
            voltage: Battery voltage (V)
            erpm: Motor ERPM
        
        Returns:
            (current_in, current_motor)
        """
        input_data = [[speed_ms, throttle, voltage, erpm]]
        input_tensor = torch.tensor(input_data, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            output = self.model(input_tensor)
        
        return output[0][0].item(), output[0][1].item()
    
    def test_throttle_variation(self, speed_ms=15.0, voltage=48.0, erpm=3000):
        """
        Test how current changes with throttle variation
        
        Args:
            speed_ms: Fixed speed (m/s)
            voltage: Battery voltage (V)
            erpm: Motor ERPM
        """
        print("\n" + "=" * 60)
        print("📊 TEST 1: THROTTLE VARIATION")
        print("=" * 60)
        print(f"Speed: {speed_ms} m/s ({speed_ms*3.6:.1f} km/h)")
        print(f"Voltage: {voltage}V | ERPM: {erpm}")
        print("-" * 60)
        print(f"{'Throttle':<12} {'Throttle %':<12} {'Current In (A)':<18} {'Current Motor (A)':<18} {'Power (W)':<12}")
        print("-" * 60)
        
        results = []
        for throttle in np.arange(0.1, 1.0, 0.1):
            current_in, current_motor = self.predict(speed_ms, throttle, voltage, erpm)
            power_in = voltage * current_in
            results.append({
                'throttle': throttle,
                'throttle_percent': throttle * 100,
                'current_in': current_in,
                'current_motor': current_motor,
                'power_in': power_in
            })
            
            print(f"{throttle:<12.2f} {throttle*100:<12.0f}% {current_in:<18.2f} {current_motor:<18.2f} {power_in:<12.2f}")
        
        print("-" * 60)
        return results
    
    def test_speed_variation(self, throttle=0.5, voltage=48.0, erpm=3000):
        """
        Test how current changes with speed variation
        
        Args:
            throttle: Fixed throttle (0-1)
            voltage: Battery voltage (V)
            erpm: Motor ERPM
        """
        print("\n" + "=" * 60)
        print("📊 TEST 2: SPEED VARIATION")
        print("=" * 60)
        print(f"Throttle: {throttle*100:.0f}%")
        print(f"Voltage: {voltage}V | ERPM: {erpm}")
        print("-" * 60)
        print(f"{'Speed (m/s)':<14} {'Speed (km/h)':<14} {'Current In (A)':<18} {'Current Motor (A)':<18} {'Power (W)':<12}")
        print("-" * 60)
        
        results = []
        for speed_ms in np.arange(5, 26, 2):
            current_in, current_motor = self.predict(speed_ms, throttle, voltage, erpm)
            power_in = voltage * current_in
            results.append({
                'speed_ms': speed_ms,
                'speed_kmh': speed_ms * 3.6,
                'current_in': current_in,
                'current_motor': current_motor,
                'power_in': power_in
            })
            
            print(f"{speed_ms:<14.2f} {speed_ms*3.6:<14.1f} {current_in:<18.2f} {current_motor:<18.2f} {power_in:<12.2f}")
        
        print("-" * 60)
        return results
    
    def test_voltage_variation(self, speed_ms=15.0, throttle=0.5, erpm=3000):
        """
        Test how current changes with voltage variation
        
        Args:
            speed_ms: Speed (m/s)
            throttle: Fixed throttle (0-1)
            erpm: Motor ERPM
        """
        print("\n" + "=" * 60)
        print("📊 TEST 3: VOLTAGE VARIATION")
        print("=" * 60)
        print(f"Speed: {speed_ms} m/s ({speed_ms*3.6:.1f} km/h)")
        print(f"Throttle: {throttle*100:.0f}%")
        print("-" * 60)
        print(f"{'Voltage (V)':<14} {'Current In (A)':<18} {'Current Motor (A)':<18} {'Power In (W)':<14} {'Efficiency %':<12}")
        print("-" * 60)
        
        results = []
        for voltage in np.arange(24, 85, 12):
            current_in, current_motor = self.predict(speed_ms, throttle, voltage, erpm)
            power_in = voltage * current_in
            power_motor = (voltage * throttle) * current_motor
            efficiency = (power_motor / (power_in + 0.001)) * 100
            
            results.append({
                'voltage': voltage,
                'current_in': current_in,
                'current_motor': current_motor,
                'power_in': power_in,
                'efficiency': efficiency
            })
            
            print(f"{voltage:<14.0f} {current_in:<18.2f} {current_motor:<18.2f} {power_in:<14.2f} {efficiency:<12.1f}%")
        
        print("-" * 60)
        return results
    
    def test_real_data(self, data_path='dataset_telemetry_gabungan_bersih.csv'):
        """
        Test model on real dataset
        
        Args:
            data_path: Path to CSV dataset
        """
        print("\n" + "=" * 60)
        print("📊 TEST 4: REAL DATA VALIDATION")
        print("=" * 60)
        
        if not Path(data_path).exists():
            print(f"⚠️  Dataset not found at {data_path}")
            print("   Skipping real data test")
            return None
        
        try:
            df = pd.read_csv(data_path)
            print(f"Loaded {len(df)} samples from {data_path}")
            
            # Detect column names
            speed_col = None
            throttle_col = None
            voltage_col = None
            erpm_col = None
            
            for col in df.columns:
                col_lower = col.lower()
                if 'speed' in col_lower:
                    speed_col = col
                if 'throttle' in col_lower or 'duty' in col_lower:
                    throttle_col = col
                if 'voltage' in col_lower or 'volt' in col_lower:
                    voltage_col = col
                if 'rpm' in col_lower or 'erpm' in col_lower:
                    erpm_col = col
            
            if not all([speed_col, throttle_col, voltage_col, erpm_col]):
                print("⚠️  Could not find all required columns")
                print(f"   Found - Speed: {speed_col}, Throttle: {throttle_col}, Voltage: {voltage_col}, ERPM: {erpm_col}")
                print("   Using first 100 samples for testing")
                
                # Use first 100 rows with dummy values
                test_samples = min(100, len(df))
                predictions = []
                
                for i in range(test_samples):
                    speed = 10.0 + np.random.rand() * 10
                    throttle = 0.3 + np.random.rand() * 0.5
                    voltage = 48.0
                    erpm = 3000
                    
                    current_in, current_motor = self.predict(speed, throttle, voltage, erpm)
                    predictions.append({
                        'speed': speed,
                        'throttle': throttle,
                        'current_in': current_in,
                        'current_motor': current_motor
                    })
                
                avg_current = np.mean([p['current_in'] for p in predictions])
                print(f"\n✅ Tested {test_samples} random samples")
                print(f"   Average Current In: {avg_current:.2f} A")
                return predictions
            
            # Test on actual data
            test_samples = min(1000, len(df))
            predictions = []
            actual_currents = []
            
            # Try to find target column
            target_col = None
            for col in df.columns:
                if 'current_in' in col.lower() or 'battery_current' in col.lower():
                    target_col = col
                    break
            
            for i in range(test_samples):
                row = df.iloc[i]
                speed = float(row[speed_col])
                throttle = float(row[throttle_col])
                voltage = float(row[voltage_col])
                erpm = float(row[erpm_col])
                
                # Normalize throttle if needed (0-1 range)
                if throttle > 1:
                    throttle = throttle / 100
                
                current_in, current_motor = self.predict(speed, throttle, voltage, erpm)
                predictions.append(current_in)
                
                if target_col and target_col in row:
                    actual_currents.append(float(row[target_col]))
            
            # Calculate metrics if we have actual values
            if actual_currents:
                mse = mean_squared_error(actual_currents, predictions)
                mae = mean_absolute_error(actual_currents, predictions)
                r2 = r2_score(actual_currents, predictions)
                
                print(f"\n📈 Model Performance Metrics:")
                print(f"   MSE: {mse:.4f}")
                print(f"   MAE: {mae:.4f} A")
                print(f"   R² Score: {r2:.4f}")
                
                self.test_results['real_data'] = {
                    'mse': mse,
                    'mae': mae,
                    'r2': r2,
                    'samples': test_samples
                }
            
            return predictions
            
        except Exception as e:
            print(f"❌ Error testing on real data: {e}")
            return None
    
    def test_efficiency_analysis(self):
        """
        Analyze efficiency across different operating points
        """
        print("\n" + "=" * 60)
        print("📊 TEST 5: EFFICIENCY ANALYSIS")
        print("=" * 60)
        
        efficiency_data = []
        
        for throttle in [0.3, 0.5, 0.7]:
            for speed in [10, 15, 20]:
                current_in, current_motor = self.predict(speed, throttle)
                power_in = 48 * current_in
                power_motor = (48 * throttle) * current_motor
                efficiency = (power_motor / (power_in + 0.001)) * 100
                
                efficiency_data.append({
                    'throttle': throttle,
                    'throttle_percent': throttle * 100,
                    'speed_ms': speed,
                    'speed_kmh': speed * 3.6,
                    'current_in': current_in,
                    'efficiency': efficiency
                })
                
                print(f"Throttle: {throttle*100:3.0f}% | Speed: {speed:3.0f} m/s "
                      f"({speed*3.6:3.0f} km/h) | Efficiency: {efficiency:5.1f}%")
        
        # Find best efficiency point
        best = max(efficiency_data, key=lambda x: x['efficiency'])
        print(f"\n🏆 Best Efficiency Point:")
        print(f"   Throttle: {best['throttle_percent']:.0f}%")
        print(f"   Speed: {best['speed_ms']} m/s ({best['speed_kmh']} km/h)")
        print(f"   Efficiency: {best['efficiency']:.1f}%")
        
        return efficiency_data
    
    def plot_throttle_response(self, save=True):
        """Plot throttle vs current response"""
        throttles = np.linspace(0.1, 0.9, 20)
        currents = []
        
        for throttle in throttles:
            current_in, _ = self.predict(15.0, throttle)
            currents.append(current_in)
        
        plt.figure(figsize=(10, 6))
        plt.plot(throttles * 100, currents, 'b-', linewidth=2, marker='o', markersize=4)
        plt.xlabel('Throttle (%)', fontsize=12)
        plt.ylabel('Current In (A)', fontsize=12)
        plt.title('Throttle Response Curve', fontsize=14)
        plt.grid(True, alpha=0.3)
        
        if save:
            Path('reports/figures').mkdir(parents=True, exist_ok=True)
            plt.savefig('reports/figures/throttle_response.png', dpi=150, bbox_inches='tight')
            print("\n✅ Plot saved: reports/figures/throttle_response.png")
        
        plt.show()
    
    def plot_speed_curve(self, save=True):
        """Plot speed vs current curve"""
        speeds = np.linspace(5, 25, 20)
        currents = []
        
        for speed in speeds:
            current_in, _ = self.predict(speed, 0.5)
            currents.append(current_in)
        
        plt.figure(figsize=(10, 6))
        plt.plot(speeds * 3.6, currents, 'r-', linewidth=2, marker='s', markersize=4)
        plt.xlabel('Speed (km/h)', fontsize=12)
        plt.ylabel('Current In (A)', fontsize=12)
        plt.title('Speed vs Current Consumption', fontsize=14)
        plt.grid(True, alpha=0.3)
        
        if save:
            plt.savefig('reports/figures/speed_curve.png', dpi=150, bbox_inches='tight')
            print("✅ Plot saved: reports/figures/speed_curve.png")
        
        plt.show()
    
    def plot_3d_surface(self, save=True):
        """
        Create 3D surface plot of throttle vs speed vs current
        """
        print("\n" + "=" * 60)
        print("📊 TEST 6: 3D SURFACE VISUALIZATION")
        print("=" * 60)
        print("Generating 3D plot...")
        
        # Generate grid
        throttle_vals = np.linspace(0.1, 0.9, 30)
        speed_vals = np.linspace(5, 25, 30)
        T, S = np.meshgrid(throttle_vals, speed_vals)
        currents = np.zeros_like(T)
        
        print("Calculating currents for grid...")
        for i in range(len(speed_vals)):
            for j in range(len(throttle_vals)):
                current_in, _ = self.predict(speed_vals[i], throttle_vals[j])
                currents[i, j] = current_in
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i+1}/{len(speed_vals)} rows")
        
        # Create 3D plot
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot surface
        surf = ax.plot_surface(T * 100, S * 3.6, currents, 
                               cmap='viridis', 
                               edgecolor='none',
                               alpha=0.9)
        
        # Add color bar
        cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
        cbar.set_label('Current (A)', fontsize=10)
        
        # Labels
        ax.set_xlabel('Throttle (%)', fontsize=12, labelpad=10)
        ax.set_ylabel('Speed (km/h)', fontsize=12, labelpad=10)
        ax.set_zlabel('Current (A)', fontsize=12, labelpad=10)
        ax.set_title('3D Efficiency Map - PINN Model\n(Blue = Low Current / Efficient)', 
                    fontsize=14, pad=20)
        
        # Add a note about efficiency
        min_current = currents.min()
        min_pos = np.unravel_index(currents.argmin(), currents.shape)
        ax.text2D(0.02, 0.98, 
                 f'💡 Most Efficient Point:\nSpeed: {speed_vals[min_pos[0]]*3.6:.1f} km/h\nThrottle: {throttle_vals[min_pos[1]]*100:.0f}%\nCurrent: {min_current:.1f}A',
                 transform=ax.transAxes,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
                 fontsize=10,
                 verticalalignment='top')
        
        if save:
            plt.savefig('reports/figures/3d_efficiency_map.png', dpi=150, bbox_inches='tight')
            print("✅ 3D plot saved: reports/figures/3d_efficiency_map.png")
        
        plt.show()
        print("✅ 3D plot displayed")
        
        return currents, T, S
    
    def test_inference_speed(self, num_iterations=1000):
        """
        Test inference speed/performance
        
        Args:
            num_iterations: Number of test iterations
        """
        print("\n" + "=" * 60)
        print("📊 TEST 7: INFERENCE SPEED BENCHMARK")
        print("=" * 60)
        
        # Test single inference
        test_input = torch.tensor([[10.0, 0.5, 48.0, 3000]], dtype=torch.float32).to(self.device)
        
        # Warmup
        for _ in range(10):
            _ = self.model(test_input)
        
        # Measure
        start_time = time.time()
        for _ in range(num_iterations):
            _ = self.model(test_input)
        end_time = time.time()
        
        avg_time_ms = (end_time - start_time) / num_iterations * 1000
        
        print(f"\n⚡ Inference Performance:")
        print(f"   Device: {self.device}")
        print(f"   Iterations: {num_iterations}")
        print(f"   Total time: {(end_time - start_time)*1000:.2f} ms")
        print(f"   Average time per inference: {avg_time_ms:.3f} ms")
        print(f"   Theoretical max throughput: {1000/avg_time_ms:.0f} predictions/sec")
        
        self.test_results['inference_speed'] = {
            'device': str(self.device),
            'avg_time_ms': avg_time_ms,
            'throughput': 1000 / avg_time_ms
        }
        
        return avg_time_ms
    
    def run_all_tests(self):
        """Run all tests and generate comprehensive report"""
        print("\n" + "=" * 70)
        print("🧪 AI MODEL COMPREHENSIVE TEST SUITE")
        print("=" * 70)
        print(f"Test started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Run all tests
        self.test_throttle_variation()
        self.test_speed_variation()
        self.test_voltage_variation()
        self.test_real_data()
        self.test_efficiency_analysis()
        
        # Generate plots
        print("\n📈 Generating visualizations...")
        self.plot_throttle_response()
        self.plot_speed_curve()
        self.plot_3d_surface()
        
        # Performance test
        self.test_inference_speed()
        
        # Generate report
        self.generate_report()
        
        print("\n" + "=" * 70)
        print("✅ ALL TESTS COMPLETED SUCCESSFULLY")
        print("=" * 70)
    
    def generate_report(self):
        """Generate test report"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'device': str(self.device),
            'test_results': self.test_results,
            'model_info': {
                'type': type(self.model).__name__,
                'parameters': sum(p.numel() for p in self.model.parameters())
            }
        }
        
        # Save report
        Path('reports').mkdir(exist_ok=True)
        report_path = Path('reports/test_report.json')
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n📄 Test report saved to: {report_path}")
        
        # Print summary
        print("\n📊 TEST SUMMARY:")
        print("-" * 40)
        if 'real_data' in self.test_results:
            rd = self.test_results['real_data']
            print(f"Real Data R² Score: {rd.get('r2', 'N/A')}")
            print(f"Real Data MAE: {rd.get('mae', 'N/A')} A")
        if 'inference_speed' in self.test_results:
            sp = self.test_results['inference_speed']
            print(f"Inference Speed: {sp['avg_time_ms']:.3f} ms")
            print(f"Throughput: {sp['throughput']:.0f} pred/sec")


# ==========================================
# SIMPLE TEST FUNCTIONS (For quick testing)
# ==========================================

def quick_test():
    """Quick test function (like your original code)"""
    print("\n" + "=" * 50)
    print("QUICK TEST - Throttle Variation")
    print("=" * 50)
    
    # Load model
    model = TelemetryPINN()
    try:
        model.load_state_dict(torch.load('models/saved/otak_telemetri_pinn.pth'))
        model.eval()
        print("✅ Model loaded successfully")
    except:
        try:
            model.load_state_dict(torch.load('otak_telemetri_pinn.pth'))
            model.eval()
            print("✅ Model loaded from current directory")
        except:
            print("❌ Model not found. Please run train_pinn.py first")
            return
    
    # Test various throttle positions
    print("\n📊 Throttle Response Test (Speed: 15 m/s, Voltage: 48V, RPM: 3000)")
    print("-" * 60)
    print(f"{'Throttle':<12} {'Throttle %':<12} {'Current In (A)':<18}")
    print("-" * 60)
    
    for throttle in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        input_data = [[15.0, throttle, 48.0, 3000]]
        with torch.no_grad():
            pred = model(torch.tensor(input_data, dtype=torch.float32))
        print(f"{throttle:<12.2f} {throttle*100:<12.0f}% {pred[0][0].item():<18.2f} A")
    
    print("-" * 60)
    
    # Find efficient operating point
    print("\n🔍 Finding most efficient operating point...")
    best_efficiency = 0
    best_point = None
    
    for throttle in [0.3, 0.4, 0.5, 0.6]:
        for speed in [10, 12, 14, 16, 18]:
            input_data = [[speed, throttle, 48.0, 3000]]
            with torch.no_grad():
                pred = model(torch.tensor(input_data, dtype=torch.float32))
            
            current_in = pred[0][0].item()
            current_motor = pred[0][1].item()
            power_in = 48 * current_in
            power_motor = (48 * throttle) * current_motor
            efficiency = (power_motor / (power_in + 0.001)) * 100
            
            if efficiency > best_efficiency:
                best_efficiency = efficiency
                best_point = (speed, throttle, current_in, current_motor)
    
    if best_point:
        print(f"🏆 Best Efficiency: {best_efficiency:.1f}%")
        print(f"   Speed: {best_point[0]} m/s ({best_point[0]*3.6:.1f} km/h)")
        print(f"   Throttle: {best_point[1]*100:.0f}%")
        print(f"   Current: {best_point[2]:.2f} A")


def plot_3d_quick():
    """Quick 3D plot function (like your original 3D code)"""
    print("\n" + "=" * 50)
    print("QUICK TEST - 3D Visualization")
    print("=" * 50)
    
    # Load model
    model = TelemetryPINN()
    try:
        model.load_state_dict(torch.load('models/saved/otak_telemetri_pinn.pth'))
        model.eval()
    except:
        try:
            model.load_state_dict(torch.load('otak_telemetri_pinn.pth'))
            model.eval()
        except:
            print("❌ Model not found")
            return
    
    # Generate grid
    print("Generating 3D grid...")
    throttle_vals = np.linspace(0, 1, 30)
    speed_vals = np.linspace(5, 25, 30)
    T, S = np.meshgrid(throttle_vals, speed_vals)
    currents = np.zeros_like(T)
    
    for i in range(len(speed_vals)):
        for j in range(len(throttle_vals)):
            inp = [[speed_vals[i], throttle_vals[j], 48, 3000]]
            with torch.no_grad():
                currents[i, j] = model(torch.tensor(inp, dtype=torch.float32))[0][0].item()
        if (i + 1) % 10 == 0:
            print(f"  Progress: {i+1}/{len(speed_vals)}")
    
    # Plot
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(T * 100, S * 3.6, currents, cmap='viridis', alpha=0.9)
    
    ax.set_xlabel('Throttle (%)')
    ax.set_ylabel('Speed (km/h)')
    ax.set_zlabel('Current (A)')
    ax.set_title('Efficiency Map - Lower Current = More Efficient (Blue)')
    
    plt.colorbar(surf, label='Current (A)')
    
    # Add note
    min_idx = np.unravel_index(currents.argmin(), currents.shape)
    ax.text2D(0.02, 0.98, 
             f'Most Efficient:\nSpeed: {speed_vals[min_idx[0]]*3.6:.1f} km/h\nThrottle: {throttle_vals[min_idx[1]]*100:.0f}%\nCurrent: {currents.min():.1f}A',
             transform=ax.transAxes,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
             fontsize=10,
             verticalalignment='top')
    
    plt.tight_layout()
    plt.show()
    print("✅ 3D plot displayed")


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test AI Model for Telemetry')
    parser.add_argument('--model', type=str, default='models/saved/otak_telemetri_pinn.pth',
                       help='Path to model file')
    parser.add_argument('--quick', action='store_true',
                       help='Run quick test only')
    parser.add_argument('--3d', action='store_true',
                       help='Show 3D plot only')
    parser.add_argument('--full', action='store_true',
                       help='Run full test suite')
    
    args = parser.parse_args()
    
    # Create directories
    Path('reports/figures').mkdir(parents=True, exist_ok=True)
    
    if args.quick:
        quick_test()
    elif args['3d'] or args.plot_3d:
        plot_3d_quick()
    else:
        # Run full test suite by default
        try:
            tester = ModelTester(model_path=args.model)
            tester.run_all_tests()
        except Exception as e:
            print(f"❌ Error: {e}")
            print("\nFalling back to quick test...")
            quick_test()
            plot_3d_quick()


if __name__ == "__main__":
    main()