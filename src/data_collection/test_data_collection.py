"""
Test script for data collection components

This script tests the basic functionality of our data collection
components to ensure they work correctly.

Author: Financial Fraud Detection Team
Date: 2024
"""

import sys
import os
import logging
from datetime import datetime, timedelta

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_collection.sec_edgar_client import SECEdgarClient
from data_collection.stock_data_fetcher import StockDataFetcher
from data_collection.insider_trading_parser import InsiderTradingParser

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_sec_edgar_client():
    """Test SEC EDGAR client functionality"""
    print("\n" + "="*50)
    print("Testing SEC EDGAR Client")
    print("="*50)
    
    try:
        # Use correct config path
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'config', 'config.yaml')
        client = SECEdgarClient(config_path)
        
        # Test getting Apple's CIK
        ticker = "AAPL"
        cik = client.get_company_cik(ticker)
        
        if cik:
            print(f"✓ Successfully got CIK {cik} for {ticker}")
            
            # Test getting recent 10-K filings
            filings = client.get_company_filings(cik, form_type="10-K")
            
            if filings:
                print(f"✓ Found {len(filings)} 10-K filings")
                print(f"  Latest filing date: {filings[0]['filing_date']}")
            else:
                print("⚠ No 10-K filings found")
        else:
            print(f"✗ Failed to get CIK for {ticker}")
            
    except Exception as e:
        print(f"✗ Error testing SEC EDGAR client: {e}")


def test_stock_data_fetcher():
    """Test stock data fetcher functionality"""
    print("\n" + "="*50)
    print("Testing Stock Data Fetcher")
    print("="*50)
    
    try:
        # Use correct config path
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'config', 'config.yaml')
        fetcher = StockDataFetcher(config_path)
        
        # Test fetching Apple stock data
        symbol = "AAPL"
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
        
        print(f"Fetching {symbol} data from {start_date} to {end_date}")
        
        data = fetcher.fetch_stock_data(symbol, start_date, end_date)
        
        if data is not None and not data.empty:
            print(f"✓ Successfully fetched {len(data)} data points")
            print(f"  Date range: {data['Date'].min()} to {data['Date'].max()}")
            print(f"  Columns: {list(data.columns)}")
            
            # Test anomaly detection
            data_with_anomalies = fetcher.detect_anomalies(data, method="zscore")
            anomaly_count = data_with_anomalies['is_anomaly'].sum()
            print(f"✓ Detected {anomaly_count} anomalies")
            
        else:
            print("✗ Failed to fetch stock data")
            
    except Exception as e:
        print(f"✗ Error testing stock data fetcher: {e}")


def test_insider_trading_parser():
    """Test insider trading parser functionality"""
    print("\n" + "="*50)
    print("Testing Insider Trading Parser")
    print("="*50)
    
    try:
        # Use correct config path
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'config', 'config.yaml')
        parser = InsiderTradingParser(config_path)
        
        # Test with Apple's CIK
        cik = "0000320193"  # Apple's CIK
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
        
        print(f"Fetching insider trading data for CIK {cik}")
        
        insider_data = parser.get_insider_trading_data(cik, start_date, end_date)
        
        if insider_data:
            print(f"✓ Found {len(insider_data)} insider trading transactions")
            
            # Test analysis
            analysis = parser.analyze_trading_patterns(insider_data)
            print(f"✓ Analysis completed")
            print(f"  Total transactions: {analysis.get('total_transactions', 0)}")
            print(f"  Unique insiders: {analysis.get('unique_insiders', 0)}")
            
            # Test risk score calculation
            risk_score = parser.calculate_risk_score(insider_data)
            print(f"✓ Risk score: {risk_score:.2f}")
            
        else:
            print("⚠ No insider trading data found (this is normal for some companies)")
            
    except Exception as e:
        print(f"✗ Error testing insider trading parser: {e}")


def main():
    """Run all tests"""
    print("Financial Fraud Detection - Data Collection Tests")
    print("=" * 60)
    
    # Test each component
    test_sec_edgar_client()
    test_stock_data_fetcher()
    test_insider_trading_parser()
    
    print("\n" + "="*60)
    print("Testing completed!")
    print("="*60)


if __name__ == "__main__":
    main()
