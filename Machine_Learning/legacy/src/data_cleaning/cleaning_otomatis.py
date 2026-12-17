import pandas as pd
import numpy as np
from typing import Optional, Tuple, List, Dict, Any
from pathlib import Path
import warnings
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')


class TelemetryDataCleaner:
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.scaler = None
        self.original_columns = None
        self.cleaning_stats = {}
        
        # Default columns untuk telemetri
        self.expected_columns = [
            'timestamp', 'speed_kmh', 'rpm', 'throttle_percent',
            'brake_pressure', 'steering_angle', 'fuel_consumption',
            'tire_temp_celsius'
        ]
        
        # Parameter dari config
        self.handle_missing = self.config.get('cleaning', {}).get('handle_missing', 'interpolate')
        self.outlier_method = self.config.get('cleaning', {}).get('outlier_method', 'iqr')
        self.outlier_threshold = self.config.get('cleaning', {}).get('outlier_threshold', 3.0)
        self.normalization = self.config.get('cleaning', {}).get('normalization', 'standard')
        self.smoothing_window = self.config.get('cleaning', {}).get('smoothing_window', 5)
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        logger.info(f"Loading data from {file_path}")
        
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Successfully loaded {len(df)} rows with {len(df.columns)} columns")
            self.original_columns = df.columns.tolist()
            return df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def validate_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            logger.warning("Empty dataframe received, returning as is")
        return df
    
        logger.info("Validating and standardizing columns")
        
        # Convert column names to lowercase and strip spaces
        df.columns = df.columns.str.lower().str.strip()
        
        # Mapping untuk standardisasi nama kolom
        column_mapping = {
            'speed': 'speed_kmh',
            'velocity': 'speed_kmh',
            'rpm': 'rpm',
            'engine_rpm': 'rpm',
            'throttle': 'throttle_percent',
            'gas': 'throttle_percent',
            'brake': 'brake_pressure',
            'brake_pressure_bar': 'brake_pressure',
            'steering': 'steering_angle',
            'steering_wheel': 'steering_angle',
            'fuel': 'fuel_consumption',
            'fuel_rate': 'fuel_consumption',
            'tire_temp': 'tire_temp_celsius',
            'tyre_temp': 'tire_temp_celsius'
        }
        
        # Rename columns yang sesuai
        for old_name, new_name in column_mapping.items():
            if old_name in df.columns and new_name not in df.columns:
                df = df.rename(columns={old_name: new_name})
        
        # Check missing expected columns
        missing_cols = [col for col in self.expected_columns if col not in df.columns]
        if missing_cols:
            logger.warning(f"Missing expected columns: {missing_cols}")
            # Create missing columns with NaN
            for col in missing_cols:
                df[col] = np.nan
        
        logger.info(f"Final columns: {df.columns.tolist()}")
        return df
    
    def handle_timestamp(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'timestamp' in df.columns:
            # Convert to datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            
            # Create time difference column (seconds)
            df['time_diff_s'] = df['timestamp'].diff().dt.total_seconds()
            df['time_diff_s'] = df['time_diff_s'].fillna(0.1)  # Default 0.1 second
            
            # Clamp unrealistic time differences
            df['time_diff_s'] = df['time_diff_s'].clip(0.01, 1.0)
            
            logger.info(f"Timestamp range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        else:
            # Create synthetic timestamp if not exists
            logger.warning("No timestamp column found, creating synthetic one")
            df['timestamp'] = pd.date_range(start='2024-01-01', periods=len(df), freq='100ms')
            df['time_diff_s'] = 0.1
        
        return df
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info(f"Handling missing values using method: {self.handle_missing}")
        
        # Hitung missing values sebelum cleaning
        missing_before = df.isnull().sum()
        logger.info(f"Missing values before: {missing_before[missing_before > 0].to_dict()}")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if self.handle_missing == 'drop':
            df = df.dropna()
            
        elif self.handle_missing == 'fill':
            fill_value = self.config.get('cleaning', {}).get('fill_value', 0)
            df[numeric_cols] = df[numeric_cols].fillna(fill_value)
            
        elif self.handle_missing == 'interpolate':
            # Interpolate untuk numeric columns
            for col in numeric_cols:
                if df[col].isnull().any():
                    df[col] = df[col].interpolate(method='linear', limit_direction='both')
            
            # Fill remaining NaN dengan forward/backward fill
            df[numeric_cols] = df[numeric_cols].fillna(method='ffill').fillna(method='bfill')
            
        elif self.handle_missing == 'median':
            for col in numeric_cols:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
        
        # Fill non-numeric columns with mode
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'unknown')
        
        # Hitung missing values setelah cleaning
        missing_after = df.isnull().sum()
        logger.info(f"Missing values after: {missing_after[missing_after > 0].to_dict()}")
        
        self.cleaning_stats['missing_values_handled'] = (missing_before - missing_after).sum()
        
        return df
    
    def remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info(f"Removing outliers using method: {self.outlier_method}")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        # Exclude timestamp and time_diff from outlier detection
        cols_to_clean = [col for col in numeric_cols if col not in ['timestamp', 'time_diff_s']]
        
        outliers_count = 0
        
        for col in cols_to_clean:
            if self.outlier_method == 'iqr':
                # IQR method
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
                outliers_count += outliers.sum()
                
                # Cap outliers instead of removing
                df[col] = df[col].clip(lower_bound, upper_bound)
                
            elif self.outlier_method == 'zscore':
                # Z-score method
                z_scores = np.abs(stats.zscore(df[col].fillna(df[col].median())))
                outliers = z_scores > self.outlier_threshold
                outliers_count += outliers.sum()
                
                # Cap outliers to threshold
                mean_val = df[col].mean()
                std_val = df[col].std()
                df[col] = df[col].clip(mean_val - self.outlier_threshold * std_val,
                                       mean_val + self.outlier_threshold * std_val)
                
            elif self.outlier_method == 'isolation_forest':
                # Isolation Forest (lebih advanced, optional)
                try:
                    from sklearn.ensemble import IsolationForest
                    iso_forest = IsolationForest(contamination=0.05, random_state=42)
                    outliers_pred = iso_forest.fit_predict(df[[col]].fillna(df[col].median()))
                    outliers = outliers_pred == -1
                    outliers_count += outliers.sum()
                    
                    # Replace outliers with median
                    median_val = df[col].median()
                    df.loc[outliers, col] = median_val
                except:
                    logger.warning(f"Isolation Forest failed for {col}, using IQR instead")
                    # Fallback to IQR
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    df[col] = df[col].clip(lower_bound, upper_bound)
        
        logger.info(f"Handled {outliers_count} outliers")
        self.cleaning_stats['outliers_handled'] = outliers_count
        
        return df
    
    def smooth_data(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.smoothing_window > 1:
            logger.info(f"Applying moving average smoothing with window={self.smoothing_window}")
            
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            cols_to_smooth = [col for col in numeric_cols if col not in ['timestamp', 'time_diff_s']]
            
            for col in cols_to_smooth:
                df[f'{col}_raw'] = df[col].copy()  # Save raw values
                df[col] = df[col].rolling(window=self.smoothing_window, min_periods=1, center=True).mean()
        
        return df
    
    def fix_negative_values(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Fixing negative values...")
    
    # Speed (km/h) tidak boleh negatif
        if 'speed_kmh' in df.columns:
            neg_count = (df['speed_kmh'] < 0).sum()
            if neg_count > 0:
                df['speed_kmh'] = df['speed_kmh'].clip(lower=0)
                logger.info(f"  Fixed {neg_count} negative speed_kmh values to 0")
    
    # Speed (m/s) tidak boleh negatif
        if 'speed_meters_per_sec' in df.columns:
            neg_count = (df['speed_meters_per_sec'] < 0).sum()
            if neg_count > 0:
                df['speed_meters_per_sec'] = df['speed_meters_per_sec'].clip(lower=0)
                logger.info(f"  Fixed {neg_count} negative speed_meters_per_sec values to 0")
    
    # Duty cycle harus antara 0-1
        if 'duty_cycle' in df.columns:
            neg_count = (df['duty_cycle'] < 0).sum()
            over_count = (df['duty_cycle'] > 1).sum()
            if neg_count > 0 or over_count > 0:
                df['duty_cycle'] = df['duty_cycle'].clip(lower=0, upper=1)
                logger.info(f"  Fixed {neg_count} negative and {over_count} >1 duty_cycle values")
    
    # Throttle percent harus antara 0-100
        if 'throttle_percent' in df.columns:
            neg_count = (df['throttle_percent'] < 0).sum()
            over_count = (df['throttle_percent'] > 100).sum()
            if neg_count > 0 or over_count > 0:
                df['throttle_percent'] = df['throttle_percent'].clip(lower=0, upper=100)
                logger.info(f"  Fixed {neg_count} negative and {over_count} >100 throttle_percent values")
    
    # RPM tidak boleh negatif (opsional, jika motor tidak pernah mundur)
        if 'rpm' in df.columns:
            neg_count = (df['rpm'] < 0).sum()
            if neg_count > 0:
                df['rpm'] = df['rpm'].clip(lower=0)
                logger.info(f"  Fixed {neg_count} negative rpm values to 0")
    
    # ERPM (electrical RPM) - biarkan negatif karena bisa menunjukkan arah putaran
    # Current motor & current in - biarkan negatif (regenerative braking)
    
        return df

    def normalize_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        logger.info(f"Normalizing features using method: {self.normalization}")
        
        # Select numeric columns to normalize (exclude timestamp and time_diff)
        cols_to_normalize = df.select_dtypes(include=[np.number]).columns
        cols_to_normalize = [col for col in cols_to_normalize if col not in ['timestamp', 'time_diff_s']]
        
        # Choose scaler
        if self.normalization == 'standard':
            scaler = StandardScaler()
        elif self.normalization == 'minmax':
            scaler = MinMaxScaler()
        elif self.normalization == 'robust':
            scaler = RobustScaler()
        else:
            logger.warning(f"Unknown normalization method: {self.normalization}, using standard")
            scaler = StandardScaler()
        
        # Fit or transform
        if fit:
            self.scaler = scaler
            normalized_values = self.scaler.fit_transform(df[cols_to_normalize])
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Please fit on training data first.")
            normalized_values = self.scaler.transform(df[cols_to_normalize])
        
        # Replace original values with normalized ones
        for i, col in enumerate(cols_to_normalize):
            df[col] = normalized_values[:, i]
        
        # Save normalization metadata
        self.cleaning_stats['normalization_method'] = self.normalization
        self.cleaning_stats['normalized_columns'] = cols_to_normalize
        
        return df
    
    def add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Adding derived features")
        
        # Set original_columns jika belum ada (untuk tracking jumlah fitur baru)
        if self.original_columns is None:
            self.original_columns = df.columns.tolist()
        
        # ==========================================
        # 1. ACCELERATION (Perubahan kecepatan)
        # ==========================================
        if 'speed_kmh' in df.columns and 'time_diff_s' in df.columns:
            df['acceleration_ms2'] = df['speed_kmh'].diff() / (df['time_diff_s'] * 3.6)
            df['acceleration_ms2'] = df['acceleration_ms2'].fillna(0).clip(-15, 15)
        
        # ==========================================
        # 2. JERK (Perubahan akselerasi)
        # ==========================================
        if 'acceleration_ms2' in df.columns and 'time_diff_s' in df.columns:
            df['jerk_ms3'] = df['acceleration_ms2'].diff() / df['time_diff_s']
            df['jerk_ms3'] = df['jerk_ms3'].fillna(0).clip(-50, 50)
        
        # ==========================================
        # 3. POWER ESTIMATE (Daya estimasi dalam kW)
        # ==========================================
        if 'rpm' in df.columns and 'throttle_percent' in df.columns:
            max_power = 200  # kW (sesuaikan dengan spesifikasi motor)
            df['power_kw'] = (df['rpm'] / 8000) * (df['throttle_percent'] / 100) * max_power
            df['power_kw'] = df['power_kw'].clip(0, max_power)
        
        # ==========================================
        # 4. FUEL EFFICIENCY (km/L) - untuk mobil konvensional
        # ==========================================
        if 'speed_kmh' in df.columns and 'fuel_consumption' in df.columns:
            df['fuel_efficiency_kml'] = df['speed_kmh'] / (df['fuel_consumption'] + 0.001)
            df['fuel_efficiency_kml'] = df['fuel_efficiency_kml'].clip(0, 50)
        
        # ==========================================
        # 5. TIRE DEGRADATION RATE (Laju degradasi ban)
        # ==========================================
        if 'tire_temp_celsius' in df.columns and 'time_diff_s' in df.columns:
            df['tire_degradation'] = df['tire_temp_celsius'].diff().abs() / df['time_diff_s']
            df['tire_degradation'] = df['tire_degradation'].fillna(0)
    
    # ==========================================
    # 6. BRAKING EFFICIENCY (Efisiensi pengereman)
    # ==========================================
        if 'brake_pressure' in df.columns and 'speed_kmh' in df.columns:
            df['braking_efficiency'] = df['speed_kmh'].diff().abs() / (df['brake_pressure'] + 0.001)
            df['braking_efficiency'] = df['braking_efficiency'].fillna(0).clip(0, 100)
    
    # ==========================================
    # 7. STEERING INTENSITY (Intensitas setir)
    # ==========================================
        if 'steering_angle' in df.columns and 'time_diff_s' in df.columns:
            df['steering_intensity'] = df['steering_angle'].diff().abs() / df['time_diff_s']
            df['steering_intensity'] = df['steering_intensity'].fillna(0)
    
    # ==========================================
    # 8. ENERGY CONSUMPTION (Wh/km) - UNTUK MOBIL LISTRIK
    # ==========================================
        if 'voltage' in df.columns and 'current_in' in df.columns and 'speed_kmh' in df.columns:
            power_watts = df['voltage'] * df['current_in']
            df['energy_consumption_wh_km'] = power_watts / (df['speed_kmh'] + 0.001)
            df['energy_consumption_wh_km'] = df['energy_consumption_wh_km'].clip(0, 500)
    
    # ==========================================
    # 9. ROLLING AVERAGE FEATURES (Rata-rata bergerak)
    # ==========================================
        windows = [5, 10, 20]
        for window in windows:
            if 'speed_kmh' in df.columns:
                df[f'speed_ma_{window}'] = df['speed_kmh'].rolling(window=window, min_periods=1).mean()
            if 'rpm' in df.columns:
                df[f'rpm_ma_{window}'] = df['rpm'].rolling(window=window, min_periods=1).mean()
            if 'current_in' in df.columns:
                df[f'current_ma_{window}'] = df['current_in'].rolling(window=window, min_periods=1).mean()
    
    # ==========================================
    # 10. EFFICIENCY SCORE (Skor efisiensi gabungan)
    # ==========================================
        if 'energy_consumption_wh_km' in df.columns:
        # Normalisasi efisiensi: semakin kecil konsumsi, semakin besar skor
            max_cons = df['energy_consumption_wh_km'].quantile(0.95)
            df['efficiency_score'] = (1 - df['energy_consumption_wh_km'] / (max_cons + 0.001)) * 100
            df['efficiency_score'] = df['efficiency_score'].clip(0, 100)
    
    # ==========================================
    # LOG JUMLAH FITUR BARU
    # ==========================================
        new_features_count = len(df.columns) - len(self.original_columns)
        logger.info(f"Added {new_features_count} derived features")
        return df

    def fix_negative_values(self, df: pd.DataFrame) -> pd.DataFrame:
    
        logger.info("Fixing negative values...")
    
    # ==========================================
    # 1. SPEED (Kecepatan) - Cek kolom yang tersedia
    # ==========================================
    
    # Kecepatan maksimal untuk mobil SEM: 50 km/jam
        MAX_SPEED_KMH = 50
        MAX_SPEED_MS = MAX_SPEED_KMH / 3.6  # ~13.89 m/s
    
    # Untuk speed_kmh
        if 'speed_kmh' in df.columns:
            neg_count = (df['speed_kmh'] < 0).sum()
        if neg_count > 0:
            df['speed_kmh'] = df['speed_kmh'].clip(lower=0)
            logger.info(f"  Fixed {neg_count} negative speed_kmh values to 0")
        
            over_count = (df['speed_kmh'] > MAX_SPEED_KMH).sum()
        if over_count > 0:
            df['speed_kmh'] = df['speed_kmh'].clip(upper=MAX_SPEED_KMH)
            logger.info(f"  Capped {over_count} speed_kmh values > {MAX_SPEED_KMH} km/h to {MAX_SPEED_KMH} km/h")
    
    # Untuk speed_meters_per_sec (jika ada)
        if 'speed_meters_per_sec' in df.columns:
            neg_count = (df['speed_meters_per_sec'] < 0).sum()
        if neg_count > 0:
            df['speed_meters_per_sec'] = df['speed_meters_per_sec'].clip(lower=0)
            logger.info(f"  Fixed {neg_count} negative speed_m/s values to 0")
        
            over_count = (df['speed_meters_per_sec'] > MAX_SPEED_MS).sum()
            if over_count > 0:
                df['speed_meters_per_sec'] = df['speed_meters_per_sec'].clip(upper=MAX_SPEED_MS)
            logger.info(f"  Capped {over_count} speed_m/s values > {MAX_SPEED_MS:.1f} m/s to {MAX_SPEED_MS:.1f} m/s")
    
    # ==========================================
    # 2. DUTY CYCLE (Harus 0-1)
    # ==========================================
        if 'duty_cycle' in df.columns:
            neg_count = (df['duty_cycle'] < 0).sum()
            over_count = (df['duty_cycle'] > 1).sum()
        if neg_count > 0 or over_count > 0:
            df['duty_cycle'] = df['duty_cycle'].clip(lower=0, upper=1)
            logger.info(f"  Fixed {neg_count} negative and {over_count} >1 duty_cycle values")
    
    # ==========================================
    # 3. THROTTLE PERCENT (Harus 0-100)
    # ==========================================
        if 'throttle_percent' in df.columns:
            neg_count = (df['throttle_percent'] < 0).sum()
            over_count = (df['throttle_percent'] > 100).sum()
        if neg_count > 0 or over_count > 0:
            df['throttle_percent'] = df['throttle_percent'].clip(lower=0, upper=100)
            logger.info(f"  Fixed {neg_count} negative and {over_count} >100 throttle_percent values")
    
    # ==========================================
    # 4. RPM (Tidak boleh negatif)
    # ==========================================
        if 'rpm' in df.columns:
            neg_count = (df['rpm'] < 0).sum()
        if neg_count > 0:
            df['rpm'] = df['rpm'].clip(lower=0)
            logger.info(f"  Fixed {neg_count} negative rpm values to 0")
    
    # ==========================================
    # 5. ERPM - TIDAK DIFILTER (biarkan negatif)
    #    ERPM negatif menunjukkan arah putaran motor
    # ==========================================
    
    # ==========================================
    # 6. CURRENT (Regenerative braking diabaikan → set ke 0)
    # ==========================================
        if 'current_in' in df.columns:
            neg_count = (df['current_in'] < 0).sum()
        if neg_count > 0:
            df['current_in'] = df['current_in'].clip(lower=0)
            logger.info(f"  Set {neg_count} negative current_in values to 0 (regenerative braking ignored)")
    
        if 'current_motor' in df.columns:
            neg_count = (df['current_motor'] < 0).sum()
        if neg_count > 0:
            df['current_motor'] = df['current_motor'].clip(lower=0)
            logger.info(f"  Set {neg_count} negative current_motor values to 0 (regenerative braking ignored)")
    
        return df

    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove duplicate rows
        
        Args:
            df: Input DataFrame
        
        Returns:
            DataFrame tanpa duplicates
        """
        before_count = len(df)
        
        # Remove exact duplicates
        df = df.drop_duplicates()
        
        # Remove near-duplicates based on timestamp (within 0.01 seconds)
        if 'timestamp' in df.columns:
            df = df.drop_duplicates(subset=['timestamp'], keep='first')
        
        after_count = len(df)
        
        if before_count > after_count:
            logger.info(f"Removed {before_count - after_count} duplicate rows")
            self.cleaning_stats['duplicates_removed'] = before_count - after_count
        
        return df
    
    def validate_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate data quality setelah cleaning
        
        Args:
            df: Cleaned DataFrame
        
        Returns:
            Dictionary dengan quality metrics
        """
        logger.info("Validating data quality")
        
        quality_metrics = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().sum(),
            'missing_percentage': (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100,
            'duplicates': df.duplicated().sum(),
            'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024
        }
        
        # Check for unrealistic values in key columns
        if 'speed_kmh' in df.columns:
            quality_metrics['speed_range'] = f"{df['speed_kmh'].min():.1f} - {df['speed_kmh'].max():.1f} km/h"
            quality_metrics['max_speed_valid'] = df['speed_kmh'].max() < 400  # F1 cars max ~370 km/h
        
        if 'rpm' in df.columns:
            quality_metrics['rpm_range'] = f"{df['rpm'].min():.0f} - {df['rpm'].max():.0f} rpm"
            quality_metrics['rpm_valid'] = (df['rpm'].max() < 15000) and (df['rpm'].min() >= 0)
        
        if 'tire_temp_celsius' in df.columns:
            quality_metrics['tire_temp_range'] = f"{df['tire_temp_celsius'].min():.1f} - {df['tire_temp_celsius'].max():.1f} °C"
            quality_metrics['tire_temp_valid'] = (df['tire_temp_celsius'].min() > -10) and (df['tire_temp_celsius'].max() < 150)
        
        logger.info(f"Data quality: {quality_metrics}")
        self.cleaning_stats['quality_metrics'] = quality_metrics
        
        return quality_metrics
    
    def save_cleaned_data(self, df: pd.DataFrame, output_path: str):
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(output_file, index=False)
        logger.info(f"Saved cleaned data to {output_path}")
        
        # Save cleaning stats
        stats_path = output_file.parent / f"{output_file.stem}_stats.json"
        import json
        import numpy as np
        
        # Convert numpy types to Python native types
        def convert_to_serializable(obj):
            if isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
                return int(obj)
            elif isinstance(obj, (np.float64, np.float32, np.float16)):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            else:
                return obj
        
        # Convert stats
        stats_serializable = convert_to_serializable(self.cleaning_stats)
        
        with open(stats_path, 'w') as f:
            json.dump(stats_serializable, f, indent=2, default=str)
        
        logger.info(f"Saved cleaning statistics to {stats_path}")
    
    def clean_pipeline(self, 
                   input_path: str, 
                   output_path: Optional[str] = None,
                   fit_scaler: bool = True) -> pd.DataFrame:
        logger.info("=" * 50)
        logger.info("Starting data cleaning pipeline")
        logger.info("=" * 50)
    
        df = self.load_data(input_path)
        df = self.validate_columns(df)
        df = self.handle_timestamp(df)
    
    # ========== TAMBAHKAN INI ==========
        df = self.fix_negative_values(df)  # ← FIX NEGATIF
    # ==================================
    
        if self.config.get('cleaning', {}).get('remove_duplicates', True):
            df = self.remove_duplicates(df)
    
        df = self.handle_missing_values(df)
        df = self.remove_outliers(df)
        df = self.smooth_data(df)
        df = self.add_derived_features(df)
        df = self.normalize_features(df, fit=fit_scaler)
    
        self.validate_data_quality(df)
    
        if output_path:
            self.save_cleaned_data(df, output_path)
    
        logger.info("=" * 50)
        logger.info("Data cleaning pipeline completed")
        logger.info("=" * 50)
    
        return df


# ============================================
# Utility Functions untuk penggunaan langsung
# ============================================

def clean_telemetry_data(input_path: str, 
                         output_path: Optional[str] = None,
                         config: Optional[Dict] = None) -> pd.DataFrame:
    """
    Convenience function untuk cleaning data telemetri
    
    Args:
        input_path: Path ke file CSV raw
        output_path: Path untuk menyimpan hasil (optional)
        config: Konfigurasi dictionary (optional)
    
    Returns:
        Cleaned DataFrame
    """
    cleaner = TelemetryDataCleaner(config)
    return cleaner.clean_pipeline(input_path, output_path)


def quick_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Quick cleaning untuk DataFrame yang sudah ada
    
    Args:
        df: Input DataFrame
    
    Returns:
        Cleaned DataFrame
    """
    cleaner = TelemetryDataCleaner()
    df = cleaner.validate_columns(df)
    df = cleaner.handle_missing_values(df)
    df = cleaner.remove_outliers(df)
    return df


# ============================================
# Main execution (for testing)
# ============================================

if __name__ == "__main__":
    # Test dengan sample data
    print("Testing Telemetry Data Cleaner...")
    
    # Create sample data
    sample_data = pd.DataFrame({
        'timestamp': pd.date_range('2024-01-01', periods=1000, freq='100ms'),
        'speed_kmh': np.random.normal(200, 50, 1000),
        'rpm': np.random.normal(6000, 1000, 1000),
        'throttle_percent': np.random.uniform(0, 100, 1000),
        'brake_pressure': np.random.uniform(0, 50, 1000),
        'steering_angle': np.random.uniform(-30, 30, 1000),
        'fuel_consumption': np.random.uniform(10, 50, 1000),
        'tire_temp_celsius': np.random.uniform(80, 120, 1000)
    })
    
    # Add some missing values
    sample_data.loc[100:105, 'speed_kmh'] = np.nan
    sample_data.loc[200:202, 'rpm'] = np.nan
    
    # Add some outliers
    sample_data.loc[300, 'speed_kmh'] = 1000
    sample_data.loc[400, 'tire_temp_celsius'] = 500
    
    # Save sample
    sample_data.to_csv('test_raw_data.csv', index=False)
    
    # Clean the data
    cleaner = TelemetryDataCleaner()
    cleaned_df = cleaner.clean_pipeline('test_raw_data.csv', 'test_cleaned_data.csv')
    
    print(f"\nOriginal shape: {sample_data.shape}")
    print(f"Cleaned shape: {cleaned_df.shape}")
    print(f"\nCleaning stats: {cleaner.cleaning_stats}")
    
    # Clean up test files
    import os
    os.remove('test_raw_data.csv')
    os.remove('test_cleaned_data.csv')
    os.remove('test_cleaned_data_stats.json')
    
    print("\nTest completed successfully!")