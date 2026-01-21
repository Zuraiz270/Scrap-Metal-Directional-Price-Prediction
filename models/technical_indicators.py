"""
Advanced Technical Indicators for Financial Features
====================================================

Comprehensive technical indicators for scrap metal price prediction:
- Trend indicators (MACD, ADX, Aroon)
- Momentum indicators (RSI, Stochastic, Williams %R)
- Volatility indicators (Bollinger Bands, ATR, Keltner Channels)
- Volume indicators (OBV, MFI, VWAP)
- Rolling statistics with multiple windows

Author: Zuraiz
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Union
import logging

logger = logging.getLogger(__name__)


class TechnicalIndicators:
    """
    Technical indicators calculator for financial time series.
    
    Provides a comprehensive set of indicators commonly used in
    commodity and stock price prediction.
    """
    
    def __init__(self, df: pd.DataFrame, price_col: str = 'close'):
        """
        Initialize with a DataFrame.
        
        Args:
            df: DataFrame with OHLCV data
            price_col: Name of the price column (close price)
        """
        self.df = df.copy()
        self.price_col = price_col
        self._detect_columns()
    
    def _detect_columns(self):
        """Detect available column names"""
        cols = self.df.columns.str.lower()
        
        # Try to find common column names
        self.open_col = next((c for c in self.df.columns if c.lower() in ['open', 'o']), None)
        self.high_col = next((c for c in self.df.columns if c.lower() in ['high', 'h']), None)
        self.low_col = next((c for c in self.df.columns if c.lower() in ['low', 'l']), None)
        self.close_col = next((c for c in self.df.columns if c.lower() in ['close', 'c', self.price_col]), self.price_col)
        self.volume_col = next((c for c in self.df.columns if c.lower() in ['volume', 'vol', 'v']), None)
    
    def add_all_indicators(
        self,
        windows: List[int] = [5, 10, 20, 50],
        include_volume: bool = True
    ) -> pd.DataFrame:
        """
        Add all available technical indicators.
        
        Args:
            windows: List of rolling window sizes
            include_volume: Whether to include volume indicators
            
        Returns:
            DataFrame with added indicators
        """
        df = self.df.copy()
        
        # Trend indicators
        df = self.add_moving_averages(df, windows)
        df = self.add_macd(df)
        
        # Momentum indicators
        df = self.add_rsi(df)
        df = self.add_stochastic(df)
        df = self.add_williams_r(df)
        df = self.add_roc(df, windows)
        
        # Volatility indicators
        df = self.add_bollinger_bands(df)
        df = self.add_atr(df)
        df = self.add_volatility(df, windows)
        
        # Rolling statistics
        df = self.add_rolling_statistics(df, windows)
        
        # Lag features
        df = self.add_lag_features(df, max_lag=10)
        
        # Returns
        df = self.add_returns(df, windows)
        
        logger.info(f"Added technical indicators. New shape: {df.shape}")
        
        return df
    
    def add_moving_averages(
        self,
        df: pd.DataFrame,
        windows: List[int] = [5, 10, 20, 50]
    ) -> pd.DataFrame:
        """Add Simple and Exponential Moving Averages"""
        
        price = df[self.close_col]
        
        for window in windows:
            # Simple Moving Average
            df[f'SMA_{window}'] = price.rolling(window=window).mean()
            
            # Exponential Moving Average
            df[f'EMA_{window}'] = price.ewm(span=window, adjust=False).mean()
            
            # Price relative to SMA
            df[f'price_to_SMA_{window}'] = price / df[f'SMA_{window}']
        
        # Golden/Death Cross signals
        if 20 in windows and 50 in windows:
            df['golden_cross'] = (df['SMA_20'] > df['SMA_50']).astype(int)
        
        return df
    
    def add_macd(
        self,
        df: pd.DataFrame,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9
    ) -> pd.DataFrame:
        """Add MACD (Moving Average Convergence Divergence)"""
        
        price = df[self.close_col]
        
        ema_fast = price.ewm(span=fast, adjust=False).mean()
        ema_slow = price.ewm(span=slow, adjust=False).mean()
        
        df['MACD'] = ema_fast - ema_slow
        df['MACD_signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
        df['MACD_histogram'] = df['MACD'] - df['MACD_signal']
        
        # MACD crossover signal
        df['MACD_crossover'] = np.where(df['MACD'] > df['MACD_signal'], 1, -1)
        
        return df
    
    def add_rsi(
        self,
        df: pd.DataFrame,
        periods: List[int] = [7, 14, 21]
    ) -> pd.DataFrame:
        """Add Relative Strength Index"""
        
        price = df[self.close_col]
        delta = price.diff()
        
        for period in periods:
            gain = delta.where(delta > 0, 0).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            
            rs = gain / (loss + 1e-10)
            df[f'RSI_{period}'] = 100 - (100 / (1 + rs))
            
            # Overbought/Oversold signals
            df[f'RSI_{period}_overbought'] = (df[f'RSI_{period}'] > 70).astype(int)
            df[f'RSI_{period}_oversold'] = (df[f'RSI_{period}'] < 30).astype(int)
        
        return df
    
    def add_stochastic(
        self,
        df: pd.DataFrame,
        k_period: int = 14,
        d_period: int = 3
    ) -> pd.DataFrame:
        """Add Stochastic Oscillator"""
        
        if self.high_col and self.low_col:
            low_min = df[self.low_col].rolling(window=k_period).min()
            high_max = df[self.high_col].rolling(window=k_period).max()
        else:
            # Use close price if high/low not available
            low_min = df[self.close_col].rolling(window=k_period).min()
            high_max = df[self.close_col].rolling(window=k_period).max()
        
        close = df[self.close_col]
        
        df['stoch_k'] = 100 * (close - low_min) / (high_max - low_min + 1e-10)
        df['stoch_d'] = df['stoch_k'].rolling(window=d_period).mean()
        
        return df
    
    def add_williams_r(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Add Williams %R"""
        
        if self.high_col and self.low_col:
            high_max = df[self.high_col].rolling(window=period).max()
            low_min = df[self.low_col].rolling(window=period).min()
        else:
            high_max = df[self.close_col].rolling(window=period).max()
            low_min = df[self.close_col].rolling(window=period).min()
        
        close = df[self.close_col]
        
        df['williams_r'] = -100 * (high_max - close) / (high_max - low_min + 1e-10)
        
        return df
    
    def add_roc(
        self,
        df: pd.DataFrame,
        periods: List[int] = [5, 10, 20]
    ) -> pd.DataFrame:
        """Add Rate of Change"""
        
        price = df[self.close_col]
        
        for period in periods:
            df[f'ROC_{period}'] = (price - price.shift(period)) / (price.shift(period) + 1e-10) * 100
        
        return df
    
    def add_bollinger_bands(
        self,
        df: pd.DataFrame,
        period: int = 20,
        std_dev: float = 2.0
    ) -> pd.DataFrame:
        """Add Bollinger Bands"""
        
        price = df[self.close_col]
        
        sma = price.rolling(window=period).mean()
        std = price.rolling(window=period).std()
        
        df['BB_middle'] = sma
        df['BB_upper'] = sma + (std * std_dev)
        df['BB_lower'] = sma - (std * std_dev)
        df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / df['BB_middle']
        df['BB_position'] = (price - df['BB_lower']) / (df['BB_upper'] - df['BB_lower'] + 1e-10)
        
        return df
    
    def add_atr(
        self,
        df: pd.DataFrame,
        periods: List[int] = [7, 14, 21]
    ) -> pd.DataFrame:
        """Add Average True Range"""
        
        if self.high_col and self.low_col:
            high = df[self.high_col]
            low = df[self.low_col]
            close = df[self.close_col]
            
            tr1 = high - low
            tr2 = abs(high - close.shift())
            tr3 = abs(low - close.shift())
            
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        else:
            # Simplified ATR using only close
            tr = abs(df[self.close_col].diff())
        
        for period in periods:
            df[f'ATR_{period}'] = tr.rolling(window=period).mean()
        
        return df
    
    def add_volatility(
        self,
        df: pd.DataFrame,
        windows: List[int] = [5, 10, 20]
    ) -> pd.DataFrame:
        """Add volatility measures"""
        
        returns = df[self.close_col].pct_change()
        
        for window in windows:
            df[f'volatility_{window}'] = returns.rolling(window=window).std()
            df[f'volatility_{window}_ann'] = df[f'volatility_{window}'] * np.sqrt(252)  # Annualized
        
        return df
    
    def add_rolling_statistics(
        self,
        df: pd.DataFrame,
        windows: List[int] = [5, 10, 20]
    ) -> pd.DataFrame:
        """Add rolling statistical features"""
        
        price = df[self.close_col]
        returns = price.pct_change()
        
        for window in windows:
            # Price statistics
            df[f'rolling_mean_{window}'] = price.rolling(window=window).mean()
            df[f'rolling_std_{window}'] = price.rolling(window=window).std()
            df[f'rolling_min_{window}'] = price.rolling(window=window).min()
            df[f'rolling_max_{window}'] = price.rolling(window=window).max()
            df[f'rolling_range_{window}'] = df[f'rolling_max_{window}'] - df[f'rolling_min_{window}']
            
            # Return statistics
            df[f'return_mean_{window}'] = returns.rolling(window=window).mean()
            df[f'return_skew_{window}'] = returns.rolling(window=window).skew()
            df[f'return_kurt_{window}'] = returns.rolling(window=window).kurt()
        
        return df
    
    def add_lag_features(
        self,
        df: pd.DataFrame,
        max_lag: int = 10,
        cols: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Add lagged features"""
        
        if cols is None:
            cols = [self.close_col]
        
        for col in cols:
            if col in df.columns:
                for lag in range(1, max_lag + 1):
                    df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        return df
    
    def add_returns(
        self,
        df: pd.DataFrame,
        periods: List[int] = [1, 5, 10, 20]
    ) -> pd.DataFrame:
        """Add return features"""
        
        price = df[self.close_col]
        
        for period in periods:
            df[f'return_{period}d'] = price.pct_change(periods=period)
            df[f'log_return_{period}d'] = np.log(price / price.shift(period))
        
        return df


def add_technical_features(
    df: pd.DataFrame,
    price_col: str = 'close',
    windows: List[int] = [5, 10, 20, 50]
) -> pd.DataFrame:
    """
    Convenience function to add all technical features.
    
    Args:
        df: Input DataFrame with price data
        price_col: Name of price column
        windows: Rolling window sizes
        
    Returns:
        DataFrame with technical features added
    """
    ti = TechnicalIndicators(df, price_col)
    return ti.add_all_indicators(windows)


if __name__ == "__main__":
    # Test with sample data
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    df = pd.DataFrame({
        'date': dates,
        'close': 100 + np.cumsum(np.random.randn(100) * 2),
        'high': 100 + np.cumsum(np.random.randn(100) * 2) + 1,
        'low': 100 + np.cumsum(np.random.randn(100) * 2) - 1,
        'volume': np.random.randint(1000, 10000, 100)
    })
    
    # Add indicators
    df_with_indicators = add_technical_features(df)
    print(f"Original columns: {len(df.columns)}")
    print(f"Columns after indicators: {len(df_with_indicators.columns)}")
    print(f"New features: {df_with_indicators.columns.tolist()[len(df.columns):][:20]}...")
