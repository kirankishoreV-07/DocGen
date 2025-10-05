"""
LSTM-Based Renewable Energy Forecasting for Hydrogen Microgrid Optimization
===========================================================================

This module implements the LSTM neural network architecture for predicting solar and wind
energy generation 24 hours ahead, using the preprocessed NASA POWER dataset.

Key Features:
- Sequence-to-sequence LSTM with 24-hour lookback
- Separate models for solar and wind forecasting
- Rolling forecast capability
- Comprehensive evaluation metrics
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import joblib
import warnings
warnings.filterwarnings('ignore')

class RenewableEnergyLSTMForecaster:
    def __init__(self, sequence_length=24, forecast_horizon=24):
        """
        Initialize the LSTM forecaster
        
        Args:
            sequence_length (int): Number of historical hours to use for prediction
            forecast_horizon (int): Number of hours to forecast ahead
        """
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.solar_model = None
        self.wind_model = None
        self.solar_scaler = None
        self.wind_scaler = None
        self.feature_columns = {}
        self.history = {}
        
    def prepare_lstm_data(self, df, target_column, feature_columns):
        """
        Prepare data for LSTM training with sequences
        
        Args:
            df (DataFrame): Input data
            target_column (str): Target variable name
            feature_columns (list): List of feature column names
            
        Returns:
            tuple: X (sequences), y (targets), scaler
        """
        print(f"Preparing LSTM data for {target_column}...")
        
        # Select relevant features
        feature_data = df[feature_columns + [target_column]].copy()
        
        # Handle any remaining NaN values
        feature_data = feature_data.fillna(method='ffill').fillna(method='bfill')
        
        # Normalize features
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(feature_data)
        
        # Create sequences
        X, y = [], []
        for i in range(self.sequence_length, len(scaled_data) - self.forecast_horizon + 1):
            # Input sequence (features)
            X.append(scaled_data[i-self.sequence_length:i, :-1])  # All features except target
            # Output sequence (target only)
            y.append(scaled_data[i:i+self.forecast_horizon, -1])  # Target column
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"Created {len(X)} sequences")
        print(f"Input shape: {X.shape}, Output shape: {y.shape}")
        
        return X, y, scaler
    
    def build_lstm_model(self, input_shape):
        """
        Build LSTM model architecture
        
        Args:
            input_shape (tuple): Shape of input sequences (timesteps, features)
            
        Returns:
            keras.Model: Compiled LSTM model
        """
        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(self.forecast_horizon, activation='linear')  # 24-hour forecast
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train_solar_model(self, df):
        """Train LSTM model for solar power forecasting"""
        print("\n" + "="*60)
        print("TRAINING SOLAR POWER FORECASTING MODEL")
        print("="*60)
        
        # Define solar-specific features
        solar_features = [
            'ALLSKY_SFC_SW_DWN', 'ALLSKY_SFC_SW_DNI', 'ALLSKY_SFC_SW_DIFF', 'CLRSKY_SFC_SW_DWN',
            'solar_elevation', 'clear_sky_index', 'cloud_coverage', 'is_daylight', 'peak_solar_hours',
            'hour', 'month', 'season', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
            'ALLSKY_SFC_SW_DWN_lag1', 'ALLSKY_SFC_SW_DWN_lag24',
            'ALLSKY_SFC_SW_DWN_rolling_mean_3h', 'ALLSKY_SFC_SW_DWN_rolling_mean_6h'
        ]
        
        # Filter available features
        available_features = [f for f in solar_features if f in df.columns]
        self.feature_columns['solar'] = available_features
        
        target_column = 'total_solar_power'
        
        # Prepare data
        X, y, scaler = self.prepare_lstm_data(df, target_column, available_features)
        self.solar_scaler = scaler
        
        # Split data (70% train, 15% val, 15% test)
        train_size = int(0.7 * len(X))
        val_size = int(0.15 * len(X))
        
        X_train = X[:train_size]
        y_train = y[:train_size]
        X_val = X[train_size:train_size + val_size]
        y_val = y[train_size:train_size + val_size]
        X_test = X[train_size + val_size:]
        y_test = y[train_size + val_size:]
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Validation set: {X_val.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        # Build model
        self.solar_model = self.build_lstm_model((X_train.shape[1], X_train.shape[2]))
        
        print("\nSolar LSTM Model Architecture:")
        self.solar_model.summary()
        
        # Define callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        ]
        
        # Train model
        print("\nTraining solar model...")
        history = self.solar_model.fit(
            X_train, y_train,
            batch_size=32,
            epochs=100,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        self.history['solar'] = history
        
        # Evaluate on test set
        test_loss, test_mae = self.solar_model.evaluate(X_test, y_test, verbose=0)
        print(f"\nSolar Model Test Results:")
        print(f"  Test Loss (MSE): {test_loss:.6f}")
        print(f"  Test MAE: {test_mae:.6f}")
        
        # Make test predictions for detailed evaluation
        y_pred = self.solar_model.predict(X_test)
        
        # Calculate additional metrics
        mse = mean_squared_error(y_test.flatten(), y_pred.flatten())
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test.flatten(), y_pred.flatten())
        r2 = r2_score(y_test.flatten(), y_pred.flatten())
        
        print(f"  RMSE: {rmse:.6f}")
        print(f"  R² Score: {r2:.6f}")
        
        return {
            'test_mse': mse,
            'test_rmse': rmse,
            'test_mae': mae,
            'test_r2': r2,
            'predictions': y_pred,
            'actual': y_test
        }
    
    def train_wind_model(self, df):
        """Train LSTM model for wind power forecasting"""
        print("\n" + "="*60)
        print("TRAINING WIND POWER FORECASTING MODEL")
        print("="*60)
        
        # Define wind-specific features
        wind_features = [
            'WS10M', 'WS50M', 'wind_shear', 'wind_power_density_10m', 'wind_power_density_50m',
            'wind_category_10m', 'wind_category_50m', 'high_wind_10m', 'high_wind_50m',
            'hour', 'month', 'season', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
            'WS10M_lag1', 'WS10M_lag24', 'WS50M_lag1', 'WS50M_lag24',
            'WS10M_rolling_mean_3h', 'WS10M_rolling_mean_6h', 'WS50M_rolling_mean_3h', 'WS50M_rolling_mean_6h'
        ]
        
        # Filter available features
        available_features = [f for f in wind_features if f in df.columns]
        self.feature_columns['wind'] = available_features
        
        target_column = 'total_wind_power'
        
        # Prepare data
        X, y, scaler = self.prepare_lstm_data(df, target_column, available_features)
        self.wind_scaler = scaler
        
        # Split data (70% train, 15% val, 15% test)
        train_size = int(0.7 * len(X))
        val_size = int(0.15 * len(X))
        
        X_train = X[:train_size]
        y_train = y[:train_size]
        X_val = X[train_size:train_size + val_size]
        y_val = y[train_size:train_size + val_size]
        X_test = X[train_size + val_size:]
        y_test = y[train_size + val_size:]
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Validation set: {X_val.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        # Build model
        self.wind_model = self.build_lstm_model((X_train.shape[1], X_train.shape[2]))
        
        print("\nWind LSTM Model Architecture:")
        self.wind_model.summary()
        
        # Define callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        ]
        
        # Train model
        print("\nTraining wind model...")
        history = self.wind_model.fit(
            X_train, y_train,
            batch_size=32,
            epochs=100,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        self.history['wind'] = history
        
        # Evaluate on test set
        test_loss, test_mae = self.wind_model.evaluate(X_test, y_test, verbose=0)
        print(f"\nWind Model Test Results:")
        print(f"  Test Loss (MSE): {test_loss:.6f}")
        print(f"  Test MAE: {test_mae:.6f}")
        
        # Make test predictions for detailed evaluation
        y_pred = self.wind_model.predict(X_test)
        
        # Calculate additional metrics
        mse = mean_squared_error(y_test.flatten(), y_pred.flatten())
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test.flatten(), y_pred.flatten())
        r2 = r2_score(y_test.flatten(), y_pred.flatten())
        
        print(f"  RMSE: {rmse:.6f}")
        print(f"  R² Score: {r2:.6f}")
        
        return {
            'test_mse': mse,
            'test_rmse': rmse,
            'test_mae': mae,
            'test_r2': r2,
            'predictions': y_pred,
            'actual': y_test
        }
    
    def forecast_renewable_energy(self, current_data, horizon_hours=24):
        """
        Generate rolling forecast for renewable energy production
        
        Args:
            current_data (DataFrame): Recent data for forecasting
            horizon_hours (int): Number of hours to forecast
            
        Returns:
            dict: Solar and wind power forecasts
        """
        if self.solar_model is None or self.wind_model is None:
            raise ValueError("Models must be trained before forecasting")
        
        forecasts = {'solar': [], 'wind': []}
        
        # Prepare solar forecast
        if len(current_data) >= self.sequence_length:
            solar_features = [f for f in self.feature_columns['solar'] if f in current_data.columns]
            solar_data = current_data[solar_features].iloc[-self.sequence_length:].values
            solar_scaled = self.solar_scaler.transform(
                np.column_stack([solar_data, np.zeros(len(solar_data))])
            )[:, :-1]  # Remove dummy target column
            
            solar_sequence = solar_scaled.reshape(1, self.sequence_length, -1)
            solar_forecast = self.solar_model.predict(solar_sequence)[0]
            
            # Inverse transform to get actual power values
            dummy_features = np.zeros((len(solar_forecast), len(self.feature_columns['solar'])))
            solar_with_dummy = np.column_stack([dummy_features, solar_forecast])
            solar_actual = self.solar_scaler.inverse_transform(solar_with_dummy)[:, -1]
            forecasts['solar'] = np.maximum(0, solar_actual)  # Ensure non-negative
        
        # Prepare wind forecast
        if len(current_data) >= self.sequence_length:
            wind_features = [f for f in self.feature_columns['wind'] if f in current_data.columns]
            wind_data = current_data[wind_features].iloc[-self.sequence_length:].values
            wind_scaled = self.wind_scaler.transform(
                np.column_stack([wind_data, np.zeros(len(wind_data))])
            )[:, :-1]  # Remove dummy target column
            
            wind_sequence = wind_scaled.reshape(1, self.sequence_length, -1)
            wind_forecast = self.wind_model.predict(wind_sequence)[0]
            
            # Inverse transform to get actual power values
            dummy_features = np.zeros((len(wind_forecast), len(self.feature_columns['wind'])))
            wind_with_dummy = np.column_stack([dummy_features, wind_forecast])
            wind_actual = self.wind_scaler.inverse_transform(wind_with_dummy)[:, -1]
            forecasts['wind'] = np.maximum(0, wind_actual)  # Ensure non-negative
        
        return forecasts
    
    def plot_training_history(self):
        """Plot training history for both models"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('LSTM Model Training History', fontsize=16, fontweight='bold')
        
        # Solar model history
        if 'solar' in self.history:
            solar_history = self.history['solar']
            
            axes[0,0].plot(solar_history.history['loss'], label='Training Loss')
            axes[0,0].plot(solar_history.history['val_loss'], label='Validation Loss')
            axes[0,0].set_title('Solar Model - Loss')
            axes[0,0].set_xlabel('Epoch')
            axes[0,0].set_ylabel('MSE Loss')
            axes[0,0].legend()
            axes[0,0].grid(True, alpha=0.3)
            
            axes[0,1].plot(solar_history.history['mae'], label='Training MAE')
            axes[0,1].plot(solar_history.history['val_mae'], label='Validation MAE')
            axes[0,1].set_title('Solar Model - MAE')
            axes[0,1].set_xlabel('Epoch')
            axes[0,1].set_ylabel('MAE')
            axes[0,1].legend()
            axes[0,1].grid(True, alpha=0.3)
        
        # Wind model history
        if 'wind' in self.history:
            wind_history = self.history['wind']
            
            axes[1,0].plot(wind_history.history['loss'], label='Training Loss')
            axes[1,0].plot(wind_history.history['val_loss'], label='Validation Loss')
            axes[1,0].set_title('Wind Model - Loss')
            axes[1,0].set_xlabel('Epoch')
            axes[1,0].set_ylabel('MSE Loss')
            axes[1,0].legend()
            axes[1,0].grid(True, alpha=0.3)
            
            axes[1,1].plot(wind_history.history['mae'], label='Training MAE')
            axes[1,1].plot(wind_history.history['val_mae'], label='Validation MAE')
            axes[1,1].set_title('Wind Model - MAE')
            axes[1,1].set_xlabel('Epoch')
            axes[1,1].set_ylabel('MAE')
            axes[1,1].legend()
            axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('d:/college/s5/datadriven/project_final/lstm_training_history.png', 
                    dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_forecast_validation(self, solar_results, wind_results, sample_days=7):
        """Plot forecast validation results"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('LSTM Forecast Validation Results', fontsize=16, fontweight='bold')
        
        # Sample predictions for visualization
        sample_hours = sample_days * 24
        
        # Solar predictions
        solar_actual = solar_results['actual'][:sample_hours].flatten()
        solar_pred = solar_results['predictions'][:sample_hours].flatten()
        
        hours = np.arange(len(solar_actual))
        axes[0,0].plot(hours, solar_actual, label='Actual', linewidth=2, alpha=0.8)
        axes[0,0].plot(hours, solar_pred, label='Predicted', linewidth=2, alpha=0.8)
        axes[0,0].set_title(f'Solar Power Forecast ({sample_days} days)')
        axes[0,0].set_xlabel('Hour')
        axes[0,0].set_ylabel('Power (kW)')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # Solar scatter plot
        axes[0,1].scatter(solar_results['actual'].flatten(), 
                         solar_results['predictions'].flatten(), 
                         alpha=0.6, s=20)
        axes[0,1].plot([0, solar_results['actual'].max()], 
                      [0, solar_results['actual'].max()], 'r--', linewidth=2)
        axes[0,1].set_xlabel('Actual Solar Power (kW)')
        axes[0,1].set_ylabel('Predicted Solar Power (kW)')
        axes[0,1].set_title(f'Solar Prediction Accuracy (R²={solar_results["test_r2"]:.3f})')
        axes[0,1].grid(True, alpha=0.3)
        
        # Wind predictions
        wind_actual = wind_results['actual'][:sample_hours].flatten()
        wind_pred = wind_results['predictions'][:sample_hours].flatten()
        
        axes[1,0].plot(hours, wind_actual, label='Actual', linewidth=2, alpha=0.8)
        axes[1,0].plot(hours, wind_pred, label='Predicted', linewidth=2, alpha=0.8)
        axes[1,0].set_title(f'Wind Power Forecast ({sample_days} days)')
        axes[1,0].set_xlabel('Hour')
        axes[1,0].set_ylabel('Power (kW)')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # Wind scatter plot
        axes[1,1].scatter(wind_results['actual'].flatten(), 
                         wind_results['predictions'].flatten(), 
                         alpha=0.6, s=20)
        axes[1,1].plot([0, wind_results['actual'].max()], 
                      [0, wind_results['actual'].max()], 'r--', linewidth=2)
        axes[1,1].set_xlabel('Actual Wind Power (kW)')
        axes[1,1].set_ylabel('Predicted Wind Power (kW)')
        axes[1,1].set_title(f'Wind Prediction Accuracy (R²={wind_results["test_r2"]:.3f})')
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('d:/college/s5/datadriven/project_final/lstm_forecast_validation.png', 
                    dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_models(self, base_path='d:/college/s5/datadriven/project_final/'):
        """Save trained models and scalers"""
        if self.solar_model:
            self.solar_model.save(f'{base_path}solar_lstm_model.h5')
            joblib.dump(self.solar_scaler, f'{base_path}solar_scaler.pkl')
        
        if self.wind_model:
            self.wind_model.save(f'{base_path}wind_lstm_model.h5')
            joblib.dump(self.wind_scaler, f'{base_path}wind_scaler.pkl')
        
        # Save feature columns
        joblib.dump(self.feature_columns, f'{base_path}feature_columns.pkl')
        
        print("Models and scalers saved successfully!")
    
    def load_models(self, base_path='d:/college/s5/datadriven/project_final/'):
        """Load pre-trained models and scalers"""
        try:
            # Load models with custom objects to handle metrics compatibility
            custom_objects = {'mse': tf.keras.metrics.MeanSquaredError()}
            self.solar_model = tf.keras.models.load_model(f'{base_path}solar_lstm_model.h5', custom_objects=custom_objects)
            self.solar_scaler = joblib.load(f'{base_path}solar_scaler.pkl')
            
            self.wind_model = tf.keras.models.load_model(f'{base_path}wind_lstm_model.h5', custom_objects=custom_objects)
            self.wind_scaler = joblib.load(f'{base_path}wind_scaler.pkl')
            
            self.feature_columns = joblib.load(f'{base_path}feature_columns.pkl')
            
            print("Models and scalers loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading models: {e}")
            return False

def main():
    """Main function to train and evaluate LSTM forecasting models"""
    print("LSTM-BASED RENEWABLE ENERGY FORECASTING")
    print("="*80)
    
    # Load preprocessed data
    print("Loading preprocessed NASA POWER data...")
    df = pd.read_csv('d:/college/s5/datadriven/project_final/preprocessed_nasa_power_data.csv', 
                     index_col=0, parse_dates=True)
    
    print(f"Data loaded: {df.shape}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    
    # Initialize forecaster
    forecaster = RenewableEnergyLSTMForecaster(sequence_length=24, forecast_horizon=24)
    
    # Train models
    solar_results = forecaster.train_solar_model(df)
    wind_results = forecaster.train_wind_model(df)
    
    # Plot results
    forecaster.plot_training_history()
    forecaster.plot_forecast_validation(solar_results, wind_results, sample_days=7)
    
    # Save models
    forecaster.save_models()
    
    # Test forecasting capability
    print("\n" + "="*60)
    print("TESTING FORECAST CAPABILITY")
    print("="*60)
    
    # Use recent data for testing
    recent_data = df.iloc[-48:]  # Last 48 hours
    forecasts = forecaster.forecast_renewable_energy(recent_data)
    
    print(f"Generated forecasts:")
    print(f"  Solar forecast (24h): mean={np.mean(forecasts['solar']):.3f} kW, max={np.max(forecasts['solar']):.3f} kW")
    print(f"  Wind forecast (24h): mean={np.mean(forecasts['wind']):.3f} kW, max={np.max(forecasts['wind']):.3f} kW")
    
    print("\n🚀 LSTM forecasting models ready for integration with NSGA-II optimizer!")
    
    return forecaster, solar_results, wind_results

if __name__ == "__main__":
    forecaster, solar_results, wind_results = main()
