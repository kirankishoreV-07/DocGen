"""
Machine learning model utilities and training pipelines.
"""

from typing import List, Dict, Any, Tuple, Optional
import pickle
import json
from pathlib import Path


class ModelTrainer:
    """Trains machine learning models with various algorithms."""
    
    def __init__(self, model_type: str = 'random_forest'):
        self.model_type = model_type
        self.model = None
        self.training_history = {}
        self.metrics = {}
    
    def train_classifier(self, X_train, y_train, hyperparameters: Optional[Dict] = None):
        """Train a classification model."""
        if hyperparameters is None:
            hyperparameters = self._get_default_hyperparameters()
        
        if self.model_type == 'random_forest':
            from sklearn.ensemble import RandomForestClassifier
            self.model = RandomForestClassifier(**hyperparameters)
        elif self.model_type == 'logistic_regression':
            from sklearn.linear_model import LogisticRegression
            self.model = LogisticRegression(**hyperparameters)
        elif self.model_type == 'svm':
            from sklearn.svm import SVC
            self.model = SVC(**hyperparameters)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        self.model.fit(X_train, y_train)
        self.training_history['hyperparameters'] = hyperparameters
        
        return self.model
    
    def train_regressor(self, X_train, y_train, hyperparameters: Optional[Dict] = None):
        """Train a regression model."""
        if hyperparameters is None:
            hyperparameters = self._get_default_hyperparameters()
        
        if self.model_type == 'random_forest':
            from sklearn.ensemble import RandomForestRegressor
            self.model = RandomForestRegressor(**hyperparameters)
        elif self.model_type == 'linear_regression':
            from sklearn.linear_model import LinearRegression
            self.model = LinearRegression(**hyperparameters)
        elif self.model_type == 'xgboost':
            import xgboost as xgb
            self.model = xgb.XGBRegressor(**hyperparameters)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        self.model.fit(X_train, y_train)
        self.training_history['hyperparameters'] = hyperparameters
        
        return self.model
    
    def _get_default_hyperparameters(self) -> Dict:
        """Get default hyperparameters for each model type."""
        defaults = {
            'random_forest': {'n_estimators': 100, 'random_state': 42},
            'logistic_regression': {'random_state': 42, 'max_iter': 1000},
            'svm': {'random_state': 42},
            'linear_regression': {},
            'xgboost': {'random_state': 42, 'n_estimators': 100}
        }
        return defaults.get(self.model_type, {})


class ModelEvaluator:
    """Evaluates trained machine learning models."""
    
    def __init__(self):
        self.evaluation_results = {}
    
    def evaluate_classifier(self, model, X_test, y_test) -> Dict[str, float]:
        """Evaluate classification model performance."""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
        
        predictions = model.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, predictions),
            'precision': precision_score(y_test, predictions, average='weighted'),
            'recall': recall_score(y_test, predictions, average='weighted'),
            'f1_score': f1_score(y_test, predictions, average='weighted')
        }
        
        # Store detailed classification report
        report = classification_report(y_test, predictions, output_dict=True)
        metrics['detailed_report'] = report
        
        self.evaluation_results['classification'] = metrics
        return metrics
    
    def evaluate_regressor(self, model, X_test, y_test) -> Dict[str, float]:
        """Evaluate regression model performance."""
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        import numpy as np
        
        predictions = model.predict(X_test)
        
        metrics = {
            'mse': mean_squared_error(y_test, predictions),
            'rmse': np.sqrt(mean_squared_error(y_test, predictions)),
            'mae': mean_absolute_error(y_test, predictions),
            'r2_score': r2_score(y_test, predictions)
        }
        
        self.evaluation_results['regression'] = metrics
        return metrics
    
    def cross_validate_model(self, model, X, y, cv_folds: int = 5) -> Dict[str, List[float]]:
        """Perform cross-validation on the model."""
        from sklearn.model_selection import cross_val_score
        
        # Determine scoring metrics based on model type
        if hasattr(model, 'predict_proba'):  # Classification
            scoring_metrics = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
        else:  # Regression
            scoring_metrics = ['neg_mean_squared_error', 'neg_mean_absolute_error', 'r2']
        
        cv_results = {}
        for metric in scoring_metrics:
            scores = cross_val_score(model, X, y, cv=cv_folds, scoring=metric)
            cv_results[metric] = scores.tolist()
            cv_results[f'{metric}_mean'] = scores.mean()
            cv_results[f'{metric}_std'] = scores.std()
        
        self.evaluation_results['cross_validation'] = cv_results
        return cv_results


class HyperparameterTuner:
    """Optimizes model hyperparameters using grid search and random search."""
    
    def __init__(self, search_type: str = 'grid'):
        self.search_type = search_type
        self.best_params = {}
        self.best_score = None
        self.search_results = {}
    
    def tune_hyperparameters(self, model, X_train, y_train, param_grid: Dict, 
                           cv_folds: int = 5, scoring: str = 'accuracy') -> Dict:
        """Tune hyperparameters using specified search strategy."""
        if self.search_type == 'grid':
            from sklearn.model_selection import GridSearchCV
            search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=cv_folds,
                scoring=scoring,
                n_jobs=-1
            )
        elif self.search_type == 'random':
            from sklearn.model_selection import RandomizedSearchCV
            search = RandomizedSearchCV(
                estimator=model,
                param_distributions=param_grid,
                n_iter=50,
                cv=cv_folds,
                scoring=scoring,
                n_jobs=-1,
                random_state=42
            )
        else:
            raise ValueError(f"Unsupported search type: {self.search_type}")
        
        search.fit(X_train, y_train)
        
        self.best_params = search.best_params_
        self.best_score = search.best_score_
        self.search_results = {
            'best_params': search.best_params_,
            'best_score': search.best_score_,
            'cv_results': search.cv_results_
        }
        
        return self.search_results


class ModelPersistence:
    """Handles saving and loading of trained models."""
    
    def __init__(self, models_dir: str = 'models'):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
    
    def save_model(self, model, model_name: str, metadata: Optional[Dict] = None):
        """Save a trained model to disk."""
        model_path = self.models_dir / f"{model_name}.pkl"
        
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        # Save metadata
        if metadata:
            metadata_path = self.models_dir / f"{model_name}_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
        
        return str(model_path)
    
    def load_model(self, model_name: str) -> Tuple[Any, Optional[Dict]]:
        """Load a saved model from disk."""
        model_path = self.models_dir / f"{model_name}.pkl"
        metadata_path = self.models_dir / f"{model_name}_metadata.json"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model {model_name} not found at {model_path}")
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        metadata = None
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        
        return model, metadata
    
    def list_models(self) -> List[str]:
        """List all saved models."""
        model_files = list(self.models_dir.glob("*.pkl"))
        return [f.stem for f in model_files]


def create_ensemble_model(models: List[Any], method: str = 'voting') -> Any:
    """Create an ensemble model from multiple trained models."""
    if method == 'voting':
        from sklearn.ensemble import VotingClassifier, VotingRegressor
        
        # Determine if classification or regression based on first model
        if hasattr(models[0], 'predict_proba'):
            estimators = [(f'model_{i}', model) for i, model in enumerate(models)]
            ensemble = VotingClassifier(estimators=estimators, voting='soft')
        else:
            estimators = [(f'model_{i}', model) for i, model in enumerate(models)]
            ensemble = VotingRegressor(estimators=estimators)
        
        return ensemble
    else:
        raise ValueError(f"Unsupported ensemble method: {method}")


def compare_models(models: Dict[str, Any], X_test, y_test, task_type: str = 'classification') -> Dict:
    """Compare performance of multiple models."""
    evaluator = ModelEvaluator()
    comparison_results = {}
    
    for model_name, model in models.items():
        if task_type == 'classification':
            metrics = evaluator.evaluate_classifier(model, X_test, y_test)
        else:
            metrics = evaluator.evaluate_regressor(model, X_test, y_test)
        
        comparison_results[model_name] = metrics
    
    return comparison_results
