"""
Advanced Ensemble Methods for Classification
=============================================

State-of-the-art ensemble methods including:
- TabNet (attention-based tabular learning)
- Stacking with meta-learner
- Enhanced Optuna optimization
- Time-series aware cross-validation

Author: Zuraiz
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
import logging
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import TimeSeriesSplit, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

# Optional imports
try:
    from pytorch_tabnet.tab_model import TabNetClassifier
    TABNET_AVAILABLE = True
except ImportError:
    TABNET_AVAILABLE = False
    logger.warning("PyTorch TabNet not available. Install with: pip install pytorch-tabnet")

try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False


@dataclass
class EnsembleConfig:
    """Configuration for ensemble training"""
    n_splits: int = 5
    use_time_series_cv: bool = True
    optuna_trials: int = 100
    optuna_timeout: int = 3600
    stacking_cv: int = 3
    use_tabnet: bool = True
    random_state: int = 42


class TimeSeriesCrossValidator:
    """
    Time-series aware cross-validation.
    
    Ensures no data leakage from future to past.
    """
    
    def __init__(self, n_splits: int = 5, gap: int = 0):
        """
        Args:
            n_splits: Number of CV folds
            gap: Number of samples to skip between train and test
        """
        self.n_splits = n_splits
        self.gap = gap
    
    def split(self, X, y=None, groups=None):
        """Generate train/test indices"""
        n_samples = len(X)
        
        if self.n_splits > n_samples:
            raise ValueError(f"Cannot have n_splits={self.n_splits} with {n_samples} samples")
        
        # Use expanding window approach
        test_size = n_samples // (self.n_splits + 1)
        
        for i in range(self.n_splits):
            train_end = test_size * (i + 1)
            test_start = train_end + self.gap
            test_end = test_start + test_size
            
            if test_end > n_samples:
                test_end = n_samples
            
            if test_start >= test_end:
                continue
            
            train_indices = np.arange(0, train_end)
            test_indices = np.arange(test_start, test_end)
            
            yield train_indices, test_indices
    
    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


class TabNetWrapper(BaseEstimator, ClassifierMixin):
    """
    Scikit-learn compatible wrapper for TabNet.
    
    TabNet is an attention-based model that:
    - Performs feature selection at each step
    - Is interpretable via attention weights
    - Achieves competitive performance on tabular data
    """
    
    def __init__(
        self,
        n_d: int = 32,
        n_a: int = 32,
        n_steps: int = 5,
        gamma: float = 1.5,
        lambda_sparse: float = 1e-4,
        max_epochs: int = 100,
        patience: int = 15,
        batch_size: int = 256,
        virtual_batch_size: int = 128,
        device: str = 'auto',
        verbose: int = 0
    ):
        self.n_d = n_d
        self.n_a = n_a
        self.n_steps = n_steps
        self.gamma = gamma
        self.lambda_sparse = lambda_sparse
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.virtual_batch_size = virtual_batch_size
        self.device = device
        self.verbose = verbose
        self.model = None
    
    def fit(self, X, y, X_val=None, y_val=None):
        """Fit the TabNet model"""
        if not TABNET_AVAILABLE:
            raise ImportError("TabNet not available. Install with: pip install pytorch-tabnet")
        
        X = np.array(X) if isinstance(X, pd.DataFrame) else X
        y = np.array(y).flatten()
        
        self.model = TabNetClassifier(
            n_d=self.n_d,
            n_a=self.n_a,
            n_steps=self.n_steps,
            gamma=self.gamma,
            lambda_sparse=self.lambda_sparse,
            device_name=self.device,
            verbose=self.verbose
        )
        
        if X_val is not None:
            X_val = np.array(X_val) if isinstance(X_val, pd.DataFrame) else X_val
            y_val = np.array(y_val).flatten()
            eval_set = [(X_val, y_val)]
        else:
            eval_set = None
        
        self.model.fit(
            X, y,
            eval_set=eval_set,
            max_epochs=self.max_epochs,
            patience=self.patience,
            batch_size=self.batch_size,
            virtual_batch_size=self.virtual_batch_size
        )
        
        return self
    
    def predict(self, X):
        """Predict class labels"""
        X = np.array(X) if isinstance(X, pd.DataFrame) else X
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        X = np.array(X) if isinstance(X, pd.DataFrame) else X
        return self.model.predict_proba(X)
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance from attention masks"""
        if self.model is None:
            raise ValueError("Model not fitted yet")
        return self.model.feature_importances_


class StackingEnsemble(BaseEstimator, ClassifierMixin):
    """
    Stacking ensemble with time-series aware cross-validation.
    
    Uses base models to generate meta-features, then trains
    a meta-learner on top.
    """
    
    def __init__(
        self,
        base_models: List[Tuple[str, Any]],
        meta_learner: Optional[Any] = None,
        cv: int = 3,
        use_time_series_cv: bool = True,
        use_probas: bool = True
    ):
        """
        Args:
            base_models: List of (name, model) tuples
            meta_learner: Meta-learner model (default: LogisticRegression)
            cv: Number of CV folds
            use_time_series_cv: Whether to use time-series CV
            use_probas: Whether to use probabilities as meta-features
        """
        self.base_models = base_models
        self.meta_learner = meta_learner or LogisticRegression(
            C=1.0, max_iter=1000, random_state=42
        )
        self.cv = cv
        self.use_time_series_cv = use_time_series_cv
        self.use_probas = use_probas
        self.fitted_base_models = []
    
    def _get_cv(self, X):
        """Get cross-validator"""
        if self.use_time_series_cv:
            return TimeSeriesCrossValidator(n_splits=self.cv)
        else:
            return StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=42)
    
    def fit(self, X, y):
        """Fit the stacking ensemble"""
        X = np.array(X) if isinstance(X, pd.DataFrame) else X
        y = np.array(y).flatten()
        
        cv = self._get_cv(X)
        
        # Generate meta-features through CV
        n_models = len(self.base_models)
        if self.use_probas:
            meta_features = np.zeros((len(X), n_models * 2))  # 2 classes
        else:
            meta_features = np.zeros((len(X), n_models))
        
        for train_idx, val_idx in cv.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train = y[train_idx]
            
            for i, (name, model) in enumerate(self.base_models):
                model_clone = clone_model(model)
                model_clone.fit(X_train, y_train)
                
                if self.use_probas:
                    preds = model_clone.predict_proba(X_val)
                    meta_features[val_idx, i*2:(i+1)*2] = preds
                else:
                    preds = model_clone.predict(X_val)
                    meta_features[val_idx, i] = preds
        
        # Fit final base models on all data
        self.fitted_base_models = []
        for name, model in self.base_models:
            model_clone = clone_model(model)
            model_clone.fit(X, y)
            self.fitted_base_models.append((name, model_clone))
        
        # Fit meta-learner
        self.meta_learner.fit(meta_features, y)
        
        logger.info(f"Stacking ensemble fitted with {len(self.base_models)} base models")
        
        return self
    
    def predict(self, X):
        """Predict class labels"""
        meta_features = self._get_meta_features(X)
        return self.meta_learner.predict(meta_features)
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        meta_features = self._get_meta_features(X)
        return self.meta_learner.predict_proba(meta_features)
    
    def _get_meta_features(self, X):
        """Generate meta-features from base models"""
        X = np.array(X) if isinstance(X, pd.DataFrame) else X
        n_models = len(self.fitted_base_models)
        
        if self.use_probas:
            meta_features = np.zeros((len(X), n_models * 2))
            for i, (name, model) in enumerate(self.fitted_base_models):
                preds = model.predict_proba(X)
                meta_features[:, i*2:(i+1)*2] = preds
        else:
            meta_features = np.zeros((len(X), n_models))
            for i, (name, model) in enumerate(self.fitted_base_models):
                meta_features[:, i] = model.predict(X)
        
        return meta_features


class OptunaEnsembleOptimizer:
    """
    Optuna-based hyperparameter optimization for ensemble weights.
    """
    
    def __init__(
        self,
        random_state: int = 42,
        n_trials: int = 100,
        timeout: Optional[int] = None,
        metric: str = 'roc_auc'
    ):
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna not available. Install with: pip install optuna")
        
        self.random_state = random_state
        self.n_trials = n_trials
        self.timeout = timeout
        self.metric = metric
        self.weights = None
        self.best_score = None
    
    def _objective(self, trial, y_true, y_preds):
        """Optuna objective function"""
        n_models = len(y_preds)
        
        # Sample weights
        weights = [
            trial.suggest_float(f'weight_{i}', 0.0, 1.0)
            for i in range(n_models)
        ]
        
        # Normalize weights
        weight_sum = sum(weights)
        if weight_sum == 0:
            return 0.0
        weights = [w / weight_sum for w in weights]
        
        # Weighted average predictions
        weighted_preds = sum(w * p for w, p in zip(weights, y_preds))
        
        # Calculate metric
        if self.metric == 'roc_auc':
            score = roc_auc_score(y_true, weighted_preds)
        elif self.metric == 'accuracy':
            score = accuracy_score(y_true, (weighted_preds > 0.5).astype(int))
        else:
            score = roc_auc_score(y_true, weighted_preds)
        
        return score
    
    def fit(self, y_true, y_preds: List[np.ndarray]) -> 'OptunaEnsembleOptimizer':
        """
        Optimize ensemble weights.
        
        Args:
            y_true: True labels
            y_preds: List of prediction probabilities from each model
            
        Returns:
            self
        """
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        sampler = TPESampler(seed=self.random_state)
        study = optuna.create_study(direction='maximize', sampler=sampler)
        
        study.optimize(
            lambda trial: self._objective(trial, y_true, y_preds),
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=False
        )
        
        # Extract optimal weights
        weights = [study.best_params[f'weight_{i}'] for i in range(len(y_preds))]
        weight_sum = sum(weights)
        self.weights = [w / weight_sum for w in weights]
        self.best_score = study.best_value
        
        logger.info(f"Optimal weights: {self.weights}, Best score: {self.best_score:.4f}")
        
        return self
    
    def predict(self, y_preds: List[np.ndarray]) -> np.ndarray:
        """Apply optimal weights to predictions"""
        if self.weights is None:
            raise ValueError("Optimizer not fitted. Call fit() first.")
        
        return sum(w * p for w, p in zip(self.weights, y_preds))


def clone_model(model):
    """Clone a model"""
    from copy import deepcopy
    return deepcopy(model)


def create_advanced_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    include_tabnet: bool = True,
    use_stacking: bool = True
) -> Dict:
    """
    Create and train an advanced ensemble.
    
    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        include_tabnet: Whether to include TabNet
        use_stacking: Whether to use stacking
        
    Returns:
        Dictionary with ensemble components
    """
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    import xgboost as xgb
    import lightgbm as lgb
    from catboost import CatBoostClassifier
    
    # Define base models
    base_models = [
        ('xgb', xgb.XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            verbosity=0, random_state=42
        )),
        ('lgb', lgb.LGBMClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            verbose=-1, random_state=42
        )),
        ('cat', CatBoostClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            verbose=False, random_state=42
        )),
        ('rf', RandomForestClassifier(
            n_estimators=100, max_depth=6, random_state=42
        )),
        ('gb', GradientBoostingClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=42
        ))
    ]
    
    # Add TabNet if available
    if include_tabnet and TABNET_AVAILABLE:
        tabnet = TabNetWrapper(
            n_d=32, n_a=32, n_steps=5,
            max_epochs=50, patience=10
        )
        base_models.append(('tabnet', tabnet))
    
    # Train models
    results = {'models': {}, 'predictions': {}}
    
    for name, model in base_models:
        logger.info(f"Training {name}...")
        if name == 'tabnet':
            model.fit(X_train, y_train, X_val, y_val)
        else:
            model.fit(X_train, y_train)
        
        # Get predictions
        val_preds = model.predict_proba(X_val)[:, 1]
        results['models'][name] = model
        results['predictions'][name] = val_preds
    
    # Optimize ensemble weights
    if OPTUNA_AVAILABLE:
        optimizer = OptunaEnsembleOptimizer(n_trials=50)
        y_preds_list = list(results['predictions'].values())
        optimizer.fit(y_val, y_preds_list)
        results['optimizer'] = optimizer
        results['weights'] = dict(zip(results['predictions'].keys(), optimizer.weights))
    
    # Stacking ensemble
    if use_stacking:
        stacking = StackingEnsemble(base_models, cv=3)
        stacking.fit(X_train, y_train)
        results['stacking'] = stacking
    
    return results


if __name__ == "__main__":
    # Test the ensemble
    from sklearn.datasets import make_classification
    
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    
    # Split
    train_size = int(len(X) * 0.8)
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]
    
    # Create ensemble
    results = create_advanced_ensemble(
        X_train, y_train, X_val, y_val,
        include_tabnet=TABNET_AVAILABLE,
        use_stacking=True
    )
    
    print("Ensemble created successfully!")
    print(f"Models: {list(results['models'].keys())}")
    if 'weights' in results:
        print(f"Optimal weights: {results['weights']}")
