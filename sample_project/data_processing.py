"""
Data processing module for machine learning workflows.
Provides utilities for data loading, cleaning, and transformation.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
from pathlib import Path
import json


class DataLoader:
    """Loads data from various sources including CSV, JSON, and databases."""
    
    def __init__(self, cache_dir: Optional[str] = None):
        """Initialize the data loader with optional caching."""
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.loaded_datasets = {}
    
    def load_csv(self, file_path: str, **kwargs) -> pd.DataFrame:
        """Load data from CSV file with automatic type inference."""
        try:
            df = pd.read_csv(file_path, **kwargs)
            self._cache_dataset(file_path, df)
            return df
        except Exception as e:
            raise ValueError(f"Failed to load CSV from {file_path}: {e}")
    
    def load_json(self, file_path: str) -> Dict:
        """Load data from JSON file."""
        with open(file_path, 'r') as f:
            data = json.load(f)
        self._cache_dataset(file_path, data)
        return data
    
    def _cache_dataset(self, key: str, data):
        """Cache loaded dataset for future use."""
        if self.cache_dir:
            self.loaded_datasets[key] = data


class DataCleaner:
    """Cleans and preprocesses data for machine learning."""
    
    def __init__(self, missing_strategy: str = 'drop'):
        self.missing_strategy = missing_strategy
        self.cleaning_stats = {}
    
    def remove_duplicates(self, df: pd.DataFrame, subset: Optional[List[str]] = None) -> pd.DataFrame:
        """Remove duplicate rows from dataframe."""
        initial_count = len(df)
        cleaned_df = df.drop_duplicates(subset=subset)
        removed_count = initial_count - len(cleaned_df)
        
        self.cleaning_stats['duplicates_removed'] = removed_count
        return cleaned_df
    
    def handle_missing_values(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Handle missing values based on strategy."""
        if columns is None:
            columns = df.columns.tolist()
        
        missing_counts = df[columns].isnull().sum()
        
        if self.missing_strategy == 'drop':
            cleaned_df = df.dropna(subset=columns)
        elif self.missing_strategy == 'fill_mean':
            cleaned_df = df.copy()
            for col in columns:
                if df[col].dtype in ['int64', 'float64']:
                    cleaned_df[col].fillna(df[col].mean(), inplace=True)
        else:
            raise ValueError(f"Unknown missing strategy: {self.missing_strategy}")
        
        self.cleaning_stats['missing_handled'] = missing_counts.to_dict()
        return cleaned_df
    
    def remove_outliers(self, df: pd.DataFrame, column: str, method: str = 'iqr') -> pd.DataFrame:
        """Remove outliers using specified method."""
        if method == 'iqr':
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            mask = (df[column] >= lower_bound) & (df[column] <= upper_bound)
            cleaned_df = df[mask]
            
            outliers_removed = len(df) - len(cleaned_df)
            self.cleaning_stats[f'outliers_removed_{column}'] = outliers_removed
            
            return cleaned_df
        else:
            raise ValueError(f"Unknown outlier removal method: {method}")


class FeatureTransformer:
    """Transforms features for machine learning models."""
    
    def __init__(self):
        self.transformations = {}
        self.fitted_transformers = {}
    
    def normalize_numeric(self, df: pd.DataFrame, columns: List[str], method: str = 'minmax') -> pd.DataFrame:
        """Normalize numeric columns."""
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        
        df_copy = df.copy()
        
        if method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'standard':
            scaler = StandardScaler()
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        df_copy[columns] = scaler.fit_transform(df_copy[columns])
        self.fitted_transformers[f'{method}_scaler'] = scaler
        
        return df_copy
    
    def encode_categorical(self, df: pd.DataFrame, columns: List[str], method: str = 'onehot') -> pd.DataFrame:
        """Encode categorical variables."""
        from sklearn.preprocessing import OneHotEncoder, LabelEncoder
        
        df_copy = df.copy()
        
        if method == 'onehot':
            encoder = OneHotEncoder(sparse=False, drop='first')
            encoded_data = encoder.fit_transform(df_copy[columns])
            
            # Create new column names
            feature_names = encoder.get_feature_names_out(columns)
            encoded_df = pd.DataFrame(encoded_data, columns=feature_names, index=df.index)
            
            # Drop original columns and add encoded ones
            df_copy = df_copy.drop(columns=columns)
            df_copy = pd.concat([df_copy, encoded_df], axis=1)
            
            self.fitted_transformers['onehot_encoder'] = encoder
            
        elif method == 'label':
            for col in columns:
                encoder = LabelEncoder()
                df_copy[col] = encoder.fit_transform(df_copy[col])
                self.fitted_transformers[f'label_encoder_{col}'] = encoder
        else:
            raise ValueError(f"Unknown encoding method: {method}")
        
        return df_copy
    
    def create_polynomial_features(self, df: pd.DataFrame, columns: List[str], degree: int = 2) -> pd.DataFrame:
        """Create polynomial features from numeric columns."""
        from sklearn.preprocessing import PolynomialFeatures
        
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        poly_features = poly.fit_transform(df[columns])
        
        # Create feature names
        feature_names = poly.get_feature_names_out(columns)
        poly_df = pd.DataFrame(poly_features, columns=feature_names, index=df.index)
        
        # Combine with original dataframe
        df_copy = df.copy()
        df_copy = pd.concat([df_copy, poly_df], axis=1)
        
        self.fitted_transformers['polynomial_features'] = poly
        
        return df_copy


def create_train_test_split(df: pd.DataFrame, target_column: str, test_size: float = 0.2, 
                           random_state: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split dataframe into training and testing sets."""
    from sklearn.model_selection import train_test_split
    
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test


def calculate_data_quality_score(df: pd.DataFrame) -> Dict[str, float]:
    """Calculate overall data quality metrics."""
    total_cells = df.shape[0] * df.shape[1]
    missing_cells = df.isnull().sum().sum()
    
    metrics = {
        'completeness': 1 - (missing_cells / total_cells),
        'uniqueness': df.drop_duplicates().shape[0] / df.shape[0],
        'consistency': 1.0,  # Simplified - would need domain-specific rules
        'validity': 1.0      # Simplified - would need validation rules
    }
    
    # Overall quality score (weighted average)
    weights = {'completeness': 0.3, 'uniqueness': 0.3, 'consistency': 0.2, 'validity': 0.2}
    overall_score = sum(metrics[key] * weights[key] for key in metrics.keys())
    metrics['overall'] = overall_score
    
    return metrics
