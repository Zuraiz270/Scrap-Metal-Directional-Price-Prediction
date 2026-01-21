"""
Configuration Management for Scrap Metal Price Prediction
========================================================

Centralized configuration using Pydantic for type safety and validation.
Supports environment variables and .env files.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Literal
import os
import json

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, use os.environ directly


@dataclass
class SentimentConfig:
    """Configuration for sentiment analysis models"""
    
    # GPT Settings
    gpt_model: str = "gpt-4-turbo"
    gpt_temperature: float = 0.1
    gpt_max_tokens: int = 150
    gpt_timeout: int = 60
    gpt_max_retries: int = 3
    
    # FinBERT Settings
    finbert_model: str = "ProsusAI/finbert"
    finbert_max_length: int = 512
    finbert_batch_size: int = 32
    
    # Ensemble Settings
    ensemble_weight_gpt: float = 0.6
    ensemble_weight_finbert: float = 0.4
    confidence_threshold: float = 0.7
    
    # Chain-of-Thought
    use_cot_prompting: bool = True
    use_few_shot: bool = True


@dataclass
class DeepLearningConfig:
    """Configuration for deep learning models"""
    
    # Transformer Settings
    transformer_d_model: int = 64
    transformer_nhead: int = 4
    transformer_num_layers: int = 2
    transformer_dropout: float = 0.1
    
    # LSTM Settings
    lstm_hidden_size: int = 128
    lstm_num_layers: int = 2
    lstm_bidirectional: bool = True
    lstm_dropout: float = 0.2
    
    # Attention Settings
    attention_heads: int = 4
    use_attention: bool = True
    
    # Training Settings
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    early_stopping_patience: int = 15
    scheduler_step_size: int = 10
    scheduler_gamma: float = 0.9


@dataclass
class FeatureEngineeringConfig:
    """Configuration for feature engineering"""
    
    # Technical Indicators
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    atr_period: int = 14
    
    # Rolling Windows
    rolling_windows: List[int] = field(default_factory=lambda: [5, 10, 20, 50])
    
    # Lag Features
    max_lag: int = 10
    use_optimal_lag_selection: bool = True
    
    # Feature Selection
    shap_n_samples: int = 100
    feature_importance_threshold: float = 0.01
    max_features: int = 150


@dataclass
class EnsembleConfig:
    """Configuration for ensemble methods"""
    
    # Optuna
    optuna_n_trials: int = 100
    optuna_timeout: Optional[int] = 3600  # 1 hour
    optuna_sampler: str = "TPESampler"
    
    # Cross-validation
    cv_n_splits: int = 5
    cv_shuffle: bool = False  # Time-series aware
    
    # Stacking
    use_stacking: bool = True
    meta_learner: str = "logistic_regression"
    
    # TabNet
    tabnet_n_d: int = 32
    tabnet_n_a: int = 32
    tabnet_n_steps: int = 5
    tabnet_gamma: float = 1.5
    tabnet_lambda_sparse: float = 1e-4


@dataclass
class DataConfig:
    """Configuration for data sources and paths"""
    
    data_dir: str = "data"
    models_dir: str = "models"
    logs_dir: str = "logs"
    
    # Tickers
    default_tickers: List[str] = field(default_factory=lambda: [
        'NUE', 'STLD', 'LKQ', 'NSC', 'CLF', 'AA', 'VMC', 'MLM', 'TXI'
    ])
    
    # ETFs
    default_etfs: List[str] = field(default_factory=lambda: [
        'XME', 'PICK', 'REMX', 'DBB', 'GLD', 'IAU', 'GDX', 'GDXJ',
        'IYM', 'XLB', 'VAW', 'FXZ', 'DJP', 'IYT'
    ])
    
    # Date Range
    default_start_date: str = "2010-01-01"


@dataclass
class ProjectConfig:
    """Master configuration combining all sub-configs"""
    
    sentiment: SentimentConfig = field(default_factory=SentimentConfig)
    deep_learning: DeepLearningConfig = field(default_factory=DeepLearningConfig)
    features: FeatureEngineeringConfig = field(default_factory=FeatureEngineeringConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    data: DataConfig = field(default_factory=DataConfig)
    
    # General
    random_state: int = 42
    device: str = "cuda"  # "cuda", "mps", or "cpu"
    verbose: bool = True
    
    @classmethod
    def from_json(cls, path: str) -> "ProjectConfig":
        """Load configuration from JSON file"""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(**data)
    
    def to_json(self, path: str) -> None:
        """Save configuration to JSON file"""
        import dataclasses
        with open(path, 'w') as f:
            json.dump(dataclasses.asdict(self), f, indent=2)


# Global configuration instance
config = ProjectConfig()


def get_config() -> ProjectConfig:
    """Get the global configuration instance"""
    return config


def get_device() -> str:
    """Get the best available device"""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
