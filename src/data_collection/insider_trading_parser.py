"""
Insider Trading Data Parser for Financial Fraud Detection

This module provides functionality to parse and analyze insider trading
data from SEC Form 4 filings for fraud detection.

Author: Financial Fraud Detection Team
Date: 2024
"""

import requests
import pandas as pd
import numpy as np
import logging
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import yaml
import os
from pathlib import Path
import re
from bs4 import BeautifulSoup

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InsiderTradingParser:
    """
    Parser for insider trading data from SEC Form 4 filings
    
    This class handles downloading, parsing, and analyzing insider
    trading transactions for fraud detection.
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize Insider Trading Parser
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.form_types = self.config['data_collection']['insider_trading']['form_types']
        self.update_frequency = self.config['data_collection']['insider_trading']['update_frequency']
        
        # SEC EDGAR base URL
        self.base_url = "https://www.sec.gov/Archives/edgar/data/"
        
        # Setup session with proper headers
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Financial Fraud Detector (your-email@example.com)',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Host': 'www.sec.gov'
        })
        
        logger.info("Insider Trading Parser initialized successfully")
    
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
    
    def get_insider_trading_data(self, cik: str, 
                               start_date: str, 
                               end_date: str) -> List[Dict]:
        """
        Get insider trading data for a company
        
        Args:
            cik: Company CIK
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            
        Returns:
            List of insider trading transactions
        """
        try:
            logger.info(f"Fetching insider trading data for CIK: {cik}")
            
            # Get company facts to find insider trading data
            url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json"
            
            response = self.session.get(url)
            response.raise_for_status()
            
            data = response.json()
            
            # Extract insider trading information
            insider_data = []
            
            # Look for insider trading in the data structure
            if 'insiderTrading' in data:
                insider_trades = data['insiderTrading']
                
                for trade in insider_trades:
                    trade_info = {
                        'cik': cik,
                        'company_name': data.get('entityName', ''),
                        'filing_date': trade.get('filingDate', ''),
                        'transaction_date': trade.get('transactionDate', ''),
                        'insider_name': trade.get('insiderName', ''),
                        'insider_title': trade.get('insiderTitle', ''),
                        'transaction_type': trade.get('transactionType', ''),
                        'shares_traded': trade.get('sharesTraded', 0),
                        'price_per_share': trade.get('pricePerShare', 0.0),
                        'total_value': trade.get('totalValue', 0.0),
                        'shares_owned_after': trade.get('sharesOwnedAfter', 0)
                    }
                    
                    # Filter by date range
                    if self._is_date_in_range(trade_info['filing_date'], start_date, end_date):
                        insider_data.append(trade_info)
            
            logger.info(f"Found {len(insider_data)} insider trading transactions")
            return insider_data
            
        except Exception as e:
            logger.error(f"Error fetching insider trading data for CIK {cik}: {e}")
            return []
    
    def _is_date_in_range(self, date_str: str, start_date: str, end_date: str) -> bool:
        """
        Check if a date is within the specified range
        
        Args:
            date_str: Date string to check
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            
        Returns:
            True if date is in range, False otherwise
        """
        try:
            if not date_str:
                return False
                
            trade_date = datetime.strptime(date_str, '%Y-%m-%d')
            start = datetime.strptime(start_date, '%Y-%m-%d')
            end = datetime.strptime(end_date, '%Y-%m-%d')
            
            return start <= trade_date <= end
            
        except ValueError:
            return False
    
    def analyze_trading_patterns(self, insider_data: List[Dict]) -> Dict:
        """
        Analyze insider trading patterns for suspicious activity
        
        Args:
            insider_data: List of insider trading transactions
            
        Returns:
            Dictionary with analysis results
        """
        try:
            if not insider_data:
                return {}
            
            df = pd.DataFrame(insider_data)
            
            analysis = {
                'total_transactions': len(df),
                'unique_insiders': df['insider_name'].nunique(),
                'date_range': {
                    'start': df['transaction_date'].min(),
                    'end': df['transaction_date'].max()
                },
                'transaction_summary': {
                    'total_shares_traded': df['shares_traded'].sum(),
                    'total_value_traded': df['total_value'].sum(),
                    'average_price': df['price_per_share'].mean(),
                    'median_price': df['price_per_share'].median()
                },
                'suspicious_patterns': self._detect_suspicious_patterns(df)
            }
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error analyzing trading patterns: {e}")
            return {}
    
    def _detect_suspicious_patterns(self, df: pd.DataFrame) -> Dict:
        """
        Detect suspicious trading patterns
        
        Args:
            df: DataFrame with insider trading data
            
        Returns:
            Dictionary with suspicious pattern flags
        """
        try:
            suspicious = {
                'large_transactions': [],
                'frequent_traders': [],
                'timing_anomalies': [],
                'price_anomalies': []
            }
            
            # Large transactions (top 5% by value)
            value_threshold = df['total_value'].quantile(0.95)
            large_trades = df[df['total_value'] > value_threshold]
            if not large_trades.empty:
                suspicious['large_transactions'] = large_trades.to_dict('records')
            
            # Frequent traders (more than 5 transactions)
            trader_counts = df['insider_name'].value_counts()
            frequent_traders = trader_counts[trader_counts > 5]
            if not frequent_traders.empty:
                suspicious['frequent_traders'] = frequent_traders.to_dict()
            
            # Price anomalies (transactions significantly above/below average)
            price_mean = df['price_per_share'].mean()
            price_std = df['price_per_share'].std()
            price_threshold = 2 * price_std
            
            price_anomalies = df[
                (df['price_per_share'] > price_mean + price_threshold) |
                (df['price_per_share'] < price_mean - price_threshold)
            ]
            if not price_anomalies.empty:
                suspicious['price_anomalies'] = price_anomalies.to_dict('records')
            
            # Timing anomalies (multiple transactions on same day)
            daily_counts = df.groupby('transaction_date').size()
            timing_anomalies = daily_counts[daily_counts > 3]
            if not timing_anomalies.empty:
                suspicious['timing_anomalies'] = timing_anomalies.to_dict()
            
            return suspicious
            
        except Exception as e:
            logger.error(f"Error detecting suspicious patterns: {e}")
            return {}
    
    def calculate_risk_score(self, insider_data: List[Dict]) -> float:
        """
        Calculate risk score for insider trading activity
        
        Args:
            insider_data: List of insider trading transactions
            
        Returns:
            Risk score between 0 and 1 (higher = more risky)
        """
        try:
            if not insider_data:
                return 0.0
            
            df = pd.DataFrame(insider_data)
            
            risk_factors = []
            
            # Factor 1: Transaction frequency
            unique_insiders = df['insider_name'].nunique()
            total_transactions = len(df)
            frequency_score = min(total_transactions / (unique_insiders * 10), 1.0)
            risk_factors.append(frequency_score)
            
            # Factor 2: Transaction size
            avg_transaction_value = df['total_value'].mean()
            size_score = min(avg_transaction_value / 1000000, 1.0)  # Normalize by $1M
            risk_factors.append(size_score)
            
            # Factor 3: Price volatility
            price_std = df['price_per_share'].std()
            price_mean = df['price_per_share'].mean()
            volatility_score = min(price_std / price_mean, 1.0) if price_mean > 0 else 0
            risk_factors.append(volatility_score)
            
            # Factor 4: Concentration (few insiders making most trades)
            trader_counts = df['insider_name'].value_counts()
            max_trader_share = trader_counts.max() / total_transactions
            concentration_score = max_trader_share
            risk_factors.append(concentration_score)
            
            # Calculate weighted average risk score
            weights = [0.3, 0.3, 0.2, 0.2]  # Adjust weights as needed
            risk_score = sum(w * f for w, f in zip(weights, risk_factors))
            
            return min(risk_score, 1.0)
            
        except Exception as e:
            logger.error(f"Error calculating risk score: {e}")
            return 0.0
    
    def save_insider_data(self, insider_data: List[Dict], 
                         cik: str, 
                         output_dir: str = "data/insider_trading") -> str:
        """
        Save insider trading data to file
        
        Args:
            insider_data: List of insider trading transactions
            cik: Company CIK
            output_dir: Output directory
            
        Returns:
            Path to saved file
        """
        try:
            # Create output directory
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            
            # Convert to DataFrame
            df = pd.DataFrame(insider_data)
            
            if df.empty:
                logger.warning(f"No insider trading data to save for CIK {cik}")
                return ""
            
            # Create filename
            start_date = df['transaction_date'].min()
            end_date = df['transaction_date'].max()
            filename = f"insider_trading_{cik}_{start_date}_{end_date}.csv"
            filepath = os.path.join(output_dir, filename)
            
            # Save to CSV
            df.to_csv(filepath, index=False)
            
            logger.info(f"Saved insider trading data to: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error saving insider trading data: {e}")
            return ""


def main():
    """
    Example usage of InsiderTradingParser
    """
    # Initialize parser
    parser = InsiderTradingParser()
    
    # Example: Get Apple's insider trading data
    cik = "0000320193"  # Apple's CIK
    start_date = "2023-01-01"
    end_date = "2024-01-01"
    
    print(f"Fetching insider trading data for CIK: {cik}")
    insider_data = parser.get_insider_trading_data(cik, start_date, end_date)
    
    if insider_data:
        print(f"Found {len(insider_data)} insider trading transactions")
        
        # Analyze patterns
        analysis = parser.analyze_trading_patterns(insider_data)
        print(f"Analysis results: {analysis}")
        
        # Calculate risk score
        risk_score = parser.calculate_risk_score(insider_data)
        print(f"Risk score: {risk_score:.2f}")
        
        # Save data
        filepath = parser.save_insider_data(insider_data, cik)
        print(f"Data saved to: {filepath}")
    else:
        print("No insider trading data found")


if __name__ == "__main__":
    main()
