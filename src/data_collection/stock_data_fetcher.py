"""
Stock Data Fetcher for Financial Fraud Detection

This module provides functionality to fetch stock price data,
volume information, and market indicators for anomaly detection.

Author: Financial Fraud Detection Team
Date: 2024
"""

import yfinance as yf
import pandas as pd
import numpy as np
import logging
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import yaml
import os
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StockDataFetcher:
    """
    Fetcher for stock market data using Yahoo Finance API
    
    This class handles downloading stock price data, calculating
    technical indicators, and preparing data for anomaly detection.
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize Stock Data Fetcher
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.symbols = self.config['data_collection']['stock_data']['symbols']
        self.data_source = self.config['data_collection']['stock_data']['data_source']
        self.update_frequency = self.config['data_collection']['stock_data']['update_frequency']
        
        logger.info(f"Stock Data Fetcher initialized with {len(self.symbols)} symbols")
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            logger.error(f"Configuration file not found: {config_path}")
            raise
        except yaml.YAMLError as e:
            logger.error(f"Error parsing configuration file: {e}")
            raise
    
    def fetch_stock_data(self, symbol: str, 
                        start_date: str, 
                        end_date: str,
                        interval: str = "1d") -> Optional[pd.DataFrame]:
        """
        Fetch stock data for a single symbol
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            interval: Data interval (1d, 1h, 5m, etc.)
            
        Returns:
            DataFrame with stock data or None if failed
        """
        try:
            logger.info(f"Fetching data for {symbol} from {start_date} to {end_date}")
            
            # Create ticker object
            ticker = yf.Ticker(symbol)
            
            # Fetch historical data
            data = ticker.history(
                start=start_date,
                end=end_date,
                interval=interval,
                auto_adjust=True,
                prepost=True
            )
            
            if data.empty:
                logger.warning(f"No data found for {symbol}")
                return None
            
            # Add symbol column
            data['symbol'] = symbol
            
            # Reset index to make date a column
            data = data.reset_index()
            
            # Add technical indicators
            data = self._add_technical_indicators(data)
            
            logger.info(f"Successfully fetched {len(data)} records for {symbol}")
            return data
            
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {e}")
            return None
    
    def fetch_multiple_stocks(self, symbols: List[str], 
                            start_date: str, 
                            end_date: str,
                            interval: str = "1d") -> Dict[str, pd.DataFrame]:
        """
        Fetch stock data for multiple symbols
        
        Args:
            symbols: List of stock ticker symbols
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            interval: Data interval
            
        Returns:
            Dictionary mapping symbols to DataFrames
        """
        results = {}
        
        for symbol in symbols:
            data = self.fetch_stock_data(symbol, start_date, end_date, interval)
            if data is not None:
                results[symbol] = data
            else:
                logger.warning(f"Skipping {symbol} due to fetch error")
        
        logger.info(f"Successfully fetched data for {len(results)}/{len(symbols)} symbols")
        return results
    
    def _add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators to stock data
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            DataFrame with additional technical indicators
        """
        try:
            # Calculate moving averages
            data['sma_20'] = data['Close'].rolling(window=20).mean()
            data['sma_50'] = data['Close'].rolling(window=50).mean()
            data['sma_200'] = data['Close'].rolling(window=200).mean()
            
            # Calculate exponential moving averages
            data['ema_12'] = data['Close'].ewm(span=12).mean()
            data['ema_26'] = data['Close'].ewm(span=26).mean()
            
            # Calculate MACD
            data['macd'] = data['ema_12'] - data['ema_26']
            data['macd_signal'] = data['macd'].ewm(span=9).mean()
            data['macd_histogram'] = data['macd'] - data['macd_signal']
            
            # Calculate RSI
            data['rsi'] = self._calculate_rsi(data['Close'])
            
            # Calculate Bollinger Bands
            bb_period = 20
            bb_std = 2
            data['bb_middle'] = data['Close'].rolling(window=bb_period).mean()
            bb_std_val = data['Close'].rolling(window=bb_period).std()
            data['bb_upper'] = data['bb_middle'] + (bb_std_val * bb_std)
            data['bb_lower'] = data['bb_middle'] - (bb_std_val * bb_std)
            
            # Calculate volatility
            data['volatility'] = data['Close'].pct_change().rolling(window=20).std()
            
            # Calculate price change percentages
            data['daily_return'] = data['Close'].pct_change()
            data['cumulative_return'] = (1 + data['daily_return']).cumprod() - 1
            
            # Calculate volume indicators
            data['volume_sma'] = data['Volume'].rolling(window=20).mean()
            data['volume_ratio'] = data['Volume'] / data['volume_sma']
            
            # Calculate price momentum
            data['momentum_5'] = data['Close'].pct_change(periods=5)
            data['momentum_10'] = data['Close'].pct_change(periods=10)
            data['momentum_20'] = data['Close'].pct_change(periods=20)
            
            return data
            
        except Exception as e:
            logger.error(f"Error calculating technical indicators: {e}")
            return data
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """
        Calculate Relative Strength Index (RSI)
        
        Args:
            prices: Series of closing prices
            period: RSI period (default 14)
            
        Returns:
            Series with RSI values
        """
        try:
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            
            return rsi
            
        except Exception as e:
            logger.error(f"Error calculating RSI: {e}")
            return pd.Series(index=prices.index, dtype=float)
    
    def detect_anomalies(self, data: pd.DataFrame, 
                        method: str = "zscore",
                        threshold: float = 3.0) -> pd.DataFrame:
        """
        Detect anomalies in stock data
        
        Args:
            data: DataFrame with stock data
            method: Anomaly detection method
            threshold: Anomaly threshold
            
        Returns:
            DataFrame with anomaly flags
        """
        try:
            data = data.copy()
            
            if method == "zscore":
                # Z-score based anomaly detection
                for column in ['Close', 'Volume', 'daily_return', 'volatility']:
                    if column in data.columns:
                        z_scores = np.abs((data[column] - data[column].mean()) / data[column].std())
                        data[f'{column}_anomaly'] = z_scores > threshold
            
            elif method == "iqr":
                # Interquartile Range based anomaly detection
                for column in ['Close', 'Volume', 'daily_return', 'volatility']:
                    if column in data.columns:
                        Q1 = data[column].quantile(0.25)
                        Q3 = data[column].quantile(0.75)
                        IQR = Q3 - Q1
                        lower_bound = Q1 - 1.5 * IQR
                        upper_bound = Q3 + 1.5 * IQR
                        data[f'{column}_anomaly'] = (data[column] < lower_bound) | (data[column] > upper_bound)
            
            # Overall anomaly flag
            anomaly_columns = [col for col in data.columns if col.endswith('_anomaly')]
            if anomaly_columns:
                data['is_anomaly'] = data[anomaly_columns].any(axis=1)
            
            return data
            
        except Exception as e:
            logger.error(f"Error detecting anomalies: {e}")
            return data
    
    def save_data(self, data: pd.DataFrame, 
                 symbol: str, 
                 output_dir: str = "data/stock_data") -> str:
        """
        Save stock data to file
        
        Args:
            data: DataFrame with stock data
            symbol: Stock symbol
            output_dir: Output directory
            
        Returns:
            Path to saved file
        """
        try:
            # Create output directory
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            
            # Create filename
            start_date = data['Date'].min().strftime('%Y%m%d')
            end_date = data['Date'].max().strftime('%Y%m%d')
            filename = f"{symbol}_{start_date}_{end_date}.csv"
            filepath = os.path.join(output_dir, filename)
            
            # Save to CSV
            data.to_csv(filepath, index=False)
            
            logger.info(f"Saved {symbol} data to: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error saving data for {symbol}: {e}")
            return ""


def main():
    """
    Example usage of StockDataFetcher
    """
    # Initialize fetcher
    fetcher = StockDataFetcher()
    
    # Fetch data for Apple
    symbol = "AAPL"
    start_date = "2023-01-01"
    end_date = "2024-01-01"
    
    print(f"Fetching data for {symbol}...")
    data = fetcher.fetch_stock_data(symbol, start_date, end_date)
    
    if data is not None:
        print(f"Data shape: {data.shape}")
        print(f"Columns: {list(data.columns)}")
        print(f"Date range: {data['Date'].min()} to {data['Date'].max()}")
        
        # Detect anomalies
        data_with_anomalies = fetcher.detect_anomalies(data, method="zscore")
        anomaly_count = data_with_anomalies['is_anomaly'].sum()
        print(f"Found {anomaly_count} anomalous data points")
        
        # Save data
        filepath = fetcher.save_data(data_with_anomalies, symbol)
        print(f"Data saved to: {filepath}")
    else:
        print("Failed to fetch data")


if __name__ == "__main__":
    main()
