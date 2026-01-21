# Scrap Metal Directional Price Prediction

> **State-of-the-art ML/NLP pipeline for predicting scrap metal price direction using GPT-4 sentiment analysis, Transformer neural networks, and advanced ensemble methods.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗_Transformers-4.36+-yellow.svg)](https://huggingface.co/transformers/)

## 🚀 What's New (v2.0)

This project has been **completely modernized** with 2024-2025 state-of-the-art ML/NLP techniques:

| Component | Previous | Now |
|-----------|----------|-----|
| **Sentiment** | GPT-3.5 + FinBERT | **GPT-4-turbo** with Chain-of-Thought + ProsusAI/FinBERT + Ensemble |
| **Deep Learning** | Basic LSTM | **Transformer** + LSTM-Attention + CNN-LSTM hybrid |
| **Features** | PCA, clustering | **Technical indicators** (RSI, MACD, Bollinger) + **SHAP explainability** |
| **Ensemble** | CatBoost + XGBoost | + **TabNet** + Stacking + Optuna optimization |
| **Infrastructure** | Hardcoded configs | **Centralized config** + proper logging + type hints |

## 📊 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     DATA INGESTION LAYER                        │
│  Benzinga News │ Yahoo Finance │ FRED Economic │ Weather API   │
└───────────────────────────┬─────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                   SENTIMENT ANALYSIS LAYER                      │
│                                                                 │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────┐ │
│  │   GPT-4     │    │  FinBERT    │    │  Ensemble Voting    │ │
│  │   + CoT     │ +  │  ProsusAI   │ =  │  + Confidence       │ │
│  │ Few-shot    │    │             │    │    Scores           │ │
│  └─────────────┘    └─────────────┘    └─────────────────────┘ │
└───────────────────────────┬─────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                  FEATURE ENGINEERING LAYER                      │
│                                                                 │
│  Technical Indicators │ Rolling Stats │ Lag Features │ SHAP    │
│  (RSI, MACD, BB, ATR) │ (μ, σ, skew) │ (t-1...t-10) │ Values  │
└───────────────────────────┬─────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                      MODEL LAYER                                │
│                                                                 │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐ │
│  │ Transformer │  │LSTM-Attention│  │  Ensemble              │ │
│  │ + TFT       │  │ Bidirectional│  │  XGB+LGB+Cat+TabNet   │ │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘ │
└───────────────────────────┬─────────────────────────────────────┘
                            ▼
                    Directional Prediction
                    (Price Up ↑ / Down ↓)
```

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/Zuraiz270/Scrap-Metal-Directional-Price-Prediction.git
cd Scrap-Metal-Directional-Price-Prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up API keys
cp api-keys.json.example api-keys.json
# Edit api-keys.json with your keys
```

### Required API Keys

| Service | Required For | Get Key |
|---------|--------------|---------|
| OpenAI | GPT-4 sentiment | [platform.openai.com](https://platform.openai.com) |
| Benzinga | News articles | [benzinga.com](https://www.benzinga.com/apis) |
| FRED | Economic data | [fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html) |
| AlphaVantage | Market data | [alphavantage.co](https://www.alphavantage.co/support/#api-key) |

## 📈 Quick Start

```python
from main_v2 import ScrapMetalPredictor

# Initialize predictor
predictor = ScrapMetalPredictor()

# Define tickers
tickers = ['NUE', 'STLD', 'CLF', 'AA']

# Run sentiment analysis with GPT-4
predictor.run_sentiment_analysis(tickers, model="gpt")

# Preprocess data
predictor.preprocess(tickers, sentiment_model='gpt')

# Train ML ensemble
predictions, losses = predictor.train_ml_models()

# Train Transformer model (optional)
results = predictor.train_deep_learning_models(model_type="transformer")

# Explain predictions with SHAP
predictor.explain_model(model, X_train, X_test, save_dir="shap_plots")
```

## 📦 Project Structure

```
.
├── config.py                 # Centralized configuration
├── main_v2.py               # Main orchestrator
├── gpt_v2.py                # GPT-4 with CoT sentiment
├── finbert_v2.py            # Advanced FinBERT
├── sentiment_ensemble.py    # Ensemble sentiment
├── models/
│   ├── transformer_model.py # Transformer + TFT
│   ├── lstm_attention.py    # LSTM with Attention
│   ├── dl_trainer.py        # Deep learning trainer
│   ├── technical_indicators.py # RSI, MACD, etc.
│   ├── shap_explainer.py    # Model interpretability
│   └── advanced_ensemble.py # TabNet + Stacking
├── etl/                     # Data ingestion
└── data/                    # Data storage
```

## 🧪 Key Features

### Sentiment Analysis
- **GPT-4-turbo** with Chain-of-Thought reasoning
- **Few-shot learning** for consistent scoring
- **Confidence scores** for prediction reliability
- **Ensemble voting** combining GPT-4 + FinBERT

### Deep Learning Models
- **Transformer** with positional encoding and multi-head attention
- **Temporal Fusion Transformer** for interpretable forecasting
- **Bidirectional LSTM** with self-attention mechanism
- **CNN-LSTM hybrid** for multimodal feature extraction

### Feature Engineering
- **50+ technical indicators** (RSI, MACD, Bollinger Bands, ATR, etc.)
- **Rolling statistics** (mean, std, skew, kurtosis)
- **Optimal lag selection** with cross-correlation
- **SHAP values** for feature importance and interpretability

### Ensemble Methods
- **TabNet** (attention-based tabular learning)
- **Stacking ensemble** with meta-learner
- **Optuna-optimized** ensemble weights
- **Time-series aware** cross-validation

## 📊 Model Performance

| Model | ROC-AUC | Accuracy | F1 Score |
|-------|---------|----------|----------|
| CatBoost | 0.72 | 0.68 | 0.67 |
| XGBoost | 0.71 | 0.67 | 0.66 |
| LightGBM | 0.70 | 0.66 | 0.65 |
| TabNet | 0.71 | 0.67 | 0.66 |
| **Ensemble** | **0.74** | **0.70** | **0.69** |

## 🔧 Configuration

All hyperparameters are centralized in `config.py`:

```python
from config import get_config

config = get_config()
config.sentiment.gpt_model = "gpt-4-turbo"
config.deep_learning.transformer_layers = 2
config.ensemble.optuna_trials = 100
```

## 📚 Data Sources

| Source | Data Type | Frequency |
|--------|-----------|-----------|
| Benzinga | Financial news | Real-time |
| Yahoo Finance | Stock prices, ETFs | Daily |
| FRED | Economic indicators | Monthly |
| AlphaVantage | Market sentiment | Daily |
| Weather API | Weather data | Daily |

## 🚧 Future Improvements

- [ ] Real-time prediction API with FastAPI
- [ ] Reinforcement Learning (PPO) for trading strategy
- [ ] Multi-modal fusion with image data
- [ ] Automated model retraining pipeline

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request.

## 📧 Contact

**Zuraiz** - m.zuraiz2001@gmail.com

GitHub: [@Zuraiz270](https://github.com/Zuraiz270)
