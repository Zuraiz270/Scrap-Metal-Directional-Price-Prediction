"""
Scrap Metal Directional Price Prediction - Main Pipeline
=========================================================

Advanced ML/NLP pipeline for predicting scrap metal price direction using:
- GPT-4 & FinBERT ensemble sentiment analysis
- Transformer and LSTM-Attention deep learning models
- Technical indicators and SHAP-based feature engineering
- TabNet and stacking ensemble methods

Author: Zuraiz
GitHub: https://github.com/Zuraiz270/Scrap-Metal-Directional-Price-Prediction
"""

import datetime
import json
import logging
import os
from typing import Dict, List, Optional, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import ETL modules
from etl.benzinga import Benzinga
from etl.alphavantage import Alphavantage
from etl.target.target import Target
from etl.fred import Fredapi
from etl.yahoofinance import Yahoo
from etl.weather import WeatherScraper
from etl.preprocess.preprocess import Preprocess

# Import model modules
from models.ingest import Ingest
from models.mlclassifier import Trainer

# Import new modules
from config import get_config, ProjectConfig


class ScrapMetalPredictor:
    """
    Main orchestrator for the Scrap Metal Price Prediction pipeline.
    
    Features:
    - Multi-source data ingestion (Benzinga, Yahoo, FRED, etc.)
    - Advanced sentiment analysis (GPT-4, FinBERT ensemble)
    - State-of-the-art ML models (Transformer, LSTM-Attention, TabNet)
    - Comprehensive feature engineering
    - Model interpretability with SHAP
    """
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        """
        Initialize the predictor.
        
        Args:
            config: Optional ProjectConfig, uses default if not provided
        """
        self.config = config or get_config()
        self.api_keys = self._load_api_keys()
        
        logger.info("Initialized ScrapMetalPredictor")
    
    def _load_api_keys(self) -> Dict:
        """Load API keys from JSON file"""
        try:
            with open("api-keys.json", "r") as f:
                api_keys = json.load(f)
                logger.info(f"Loaded API keys for: {', '.join(api_keys.keys())}")
            return api_keys
        except FileNotFoundError:
            logger.warning("api-keys.json not found. Some features may not work.")
            return {}
    
    def update_target(self):
        """Update target data (scrap metal prices)"""
        logger.info("Updating target data...")
        target = Target()
        target.update()
    
    def fetch_data(
        self,
        tick_list: List[str],
        etfs: Optional[List[str]] = None,
        topics: Optional[List[str]] = None,
        fromdate: str = "2000-01-01",
        todate: Optional[str] = None,
        benzinga: bool = True,
        yahoo: bool = True,
        fred: bool = True,
        alpha: bool = True,
        weather: bool = True,
        target: bool = True
    ):
        """
        Fetch data from all sources.
        
        Args:
            tick_list: List of stock tickers
            etfs: List of ETF symbols
            topics: List of news topics for AlphaVantage
            fromdate: Start date for data
            todate: End date (defaults to today)
            benzinga: Fetch Benzinga news
            yahoo: Fetch Yahoo Finance data
            fred: Fetch FRED economic data
            alpha: Fetch AlphaVantage data
            weather: Fetch weather data
            target: Update target prices
        """
        todate = todate or datetime.datetime.today().strftime("%Y-%m-%d")
        
        if target:
            self.update_target()
        
        if benzinga:
            logger.info("Fetching Benzinga news...")
            Benzinga(tick_list, etfs=etfs, api_keys=self.api_keys).pull_batch_benzinga(fromdate, todate)
        
        if yahoo:
            logger.info("Fetching Yahoo Finance data...")
            yahoo_client = Yahoo(tick_list, etfs, 'monthly', self.api_keys, fromdate, todate)
            yahoo_client.fetch_data()
            yahoo_client.export_as_csv()
        
        if fred:
            logger.info("Fetching FRED economic data...")
            fred_client = Fredapi(self.api_keys, fromdate, todate)
            fred_client.fetch_scrap()
            fred_client.fetch_macro_data()
        
        if alpha:
            logger.info("Fetching AlphaVantage data...")
            alpha_client = Alphavantage(self.api_keys)
            alpha_client.main(topic_list=topics)
        
        if weather:
            logger.info("Fetching weather data...")
            weather_client = WeatherScraper(self.api_keys)
            weather_client.scrape_weather_data()
    
    def run_sentiment_analysis(
        self,
        tick_list: List[str],
        model: str = "ensemble"
    ):
        """
        Run sentiment analysis on news articles.
        
        Args:
            tick_list: List of tickers to analyze
            model: Sentiment model to use ("gpt", "finbert", or "ensemble")
        """
        logger.info(f"Running sentiment analysis with {model} model...")
        
        if model == "gpt":
            from gpt_v2 import AdvancedGPT
            for tick in tick_list:
                try:
                    gpt = AdvancedGPT(tick, model="gpt-4-turbo", load=True)
                    gpt.main()
                except Exception as e:
                    logger.error(f"Failed sentiment for {tick}: {e}")
        
        elif model == "finbert":
            from finbert_v2 import AdvancedFinBert
            for tick in tick_list:
                try:
                    finbert = AdvancedFinBert(tick, load=True)
                    finbert.main()
                except Exception as e:
                    logger.error(f"Failed sentiment for {tick}: {e}")
        
        elif model == "ensemble":
            from sentiment_ensemble import SentimentEnsemble
            for tick in tick_list:
                try:
                    ensemble = SentimentEnsemble(tick)
                    # Batch process articles
                    logger.info(f"Processing {tick} with ensemble...")
                except Exception as e:
                    logger.error(f"Failed sentiment for {tick}: {e}")
    
    def preprocess(
        self,
        tick_list: List[str],
        sentiment_model: str = "gpt"
    ) -> None:
        """
        Preprocess data for model training.
        
        Args:
            tick_list: List of tickers
            sentiment_model: Which sentiment model's output to use
        """
        logger.info("Preprocessing data...")
        pipeline = Preprocess(tick_list)
        pipeline.main(
            benzinga=False,
            sentiment_model=sentiment_model
        )
    
    def train_ml_models(
        self,
        val: bool = False,
        drop_unimportant: bool = False,
        transform: bool = True,
        scale: bool = False
    ) -> Tuple:
        """
        Train machine learning models.
        
        Args:
            val: Whether to create validation set
            drop_unimportant: Whether to drop unimportant features
            transform: Whether to apply transformations
            scale: Whether to scale features
            
        Returns:
            Tuple of (predictions, losses)
        """
        logger.info("Training ML models...")
        
        ingest = Ingest()
        X_train, X_val, X_test, y_train, y_val, y_test = ingest.split(
            val=val,
            drop_unimportant=drop_unimportant,
            transform=transform,
            scale=scale
        )
        
        trainer = Trainer()
        test_preds, losses = trainer.main(X_train, X_test, y_train, y_test)
        
        return test_preds, losses
    
    def train_deep_learning_models(
        self,
        model_type: str = "transformer"
    ) -> Dict:
        """
        Train deep learning models.
        
        Args:
            model_type: Type of model ("transformer", "lstm_attention", "conv_lstm")
            
        Returns:
            Dictionary with training results
        """
        logger.info(f"Training {model_type} model...")
        
        from models.dl_trainer import train_deep_learning_model
        
        ingest = Ingest()
        X_train, X_val, X_test, y_train, y_val, y_test = ingest.split(val=True)
        
        trainer, history = train_deep_learning_model(
            X_train.values, y_train.values,
            X_val.values, y_val.values,
            model_type=model_type
        )
        
        # Evaluate
        metrics = trainer.evaluate(X_test.values, y_test.values)
        logger.info(f"Test metrics: {metrics}")
        
        return {
            'trainer': trainer,
            'history': history,
            'metrics': metrics
        }
    
    def train_advanced_ensemble(self) -> Dict:
        """
        Train advanced ensemble with TabNet and stacking.
        
        Returns:
            Dictionary with ensemble results
        """
        logger.info("Training advanced ensemble...")
        
        from models.advanced_ensemble import create_advanced_ensemble
        
        ingest = Ingest()
        X_train, X_val, X_test, y_train, y_val, y_test = ingest.split(val=True)
        
        results = create_advanced_ensemble(
            X_train.values, y_train.values,
            X_val.values, y_val.values,
            include_tabnet=True,
            use_stacking=True
        )
        
        return results
    
    def explain_model(
        self,
        model,
        X_train,
        X_test,
        save_dir: str = "shap_plots"
    ) -> Dict:
        """
        Generate SHAP explanations for a model.
        
        Args:
            model: Trained model
            X_train: Training data
            X_test: Test data
            save_dir: Directory to save plots
            
        Returns:
            Dictionary with explanation results
        """
        logger.info("Generating SHAP explanations...")
        
        from models.shap_explainer import explain_model
        
        return explain_model(
            model, X_train, X_test,
            model_type="tree",
            n_top_features=20,
            save_dir=save_dir
        )


def main():
    """Main execution function"""
    # Initialize predictor
    predictor = ScrapMetalPredictor()
    
    # Define tickers
    tick_list = [
        'NUE', 'STLD', 'LKQ', 'NSC', 'CLF', 
        'AA', 'VMC', 'MLM', 'TXI'
    ]
    
    etfs = [
        'XME', 'PICK', 'REMX', 'DBB', 'GLD', 
        'IAU', 'GDX', 'GDXJ', 'IYM', 'XLB', 
        'VAW', 'FXZ', 'DJP', 'IYT'
    ]
    
    topics = [
        'financial_markets',
        'economy_monetary',
        'economy_macro',
        'energy_transportation'
    ]
    
    # Run pipeline
    fromdate = "2010-01-01"
    todate = datetime.datetime.today().strftime("%Y-%m-%d")
    
    # 1. Update target prices
    # predictor.update_target()
    
    # 2. Fetch data (uncomment to run)
    # predictor.fetch_data(
    #     tick_list, etfs=etfs, topics=topics,
    #     fromdate=fromdate, todate=todate,
    #     benzinga=False, yahoo=False, fred=False,
    #     alpha=False, weather=False, target=False
    # )
    
    # 3. Run sentiment analysis (uncomment to run)
    # predictor.run_sentiment_analysis(tick_list, model="ensemble")
    
    # 4. Preprocess data
    predictor.preprocess(tick_list, sentiment_model='gpt')
    
    # 5. Train ML models
    test_preds, losses = predictor.train_ml_models()
    logger.info(f"ML model losses: {losses}")
    
    # 6. Train deep learning (optional)
    # dl_results = predictor.train_deep_learning_models(model_type="transformer")
    
    # 7. Train advanced ensemble (optional)
    # ensemble_results = predictor.train_advanced_ensemble()
    
    logger.info("Pipeline completed successfully!")
    
    return losses


if __name__ == "__main__":
    main()
