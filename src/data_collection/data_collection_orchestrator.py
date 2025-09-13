"""
Data Collection Orchestrator for Financial Fraud Detection

This module coordinates the collection of all data sources including
SEC filings, stock data, and insider trading information.

Author: Financial Fraud Detection Team
Date: 2024
"""

import logging
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import yaml
import os
from pathlib import Path

from sec_edgar_client import SECEdgarClient
from stock_data_fetcher import StockDataFetcher
from insider_trading_parser import InsiderTradingParser

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCollectionOrchestrator:
    """
    Orchestrator for collecting all financial data sources
    
    This class coordinates the collection of SEC filings, stock data,
    and insider trading information for comprehensive fraud detection.
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize Data Collection Orchestrator
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        
        # Initialize data collection clients
        self.sec_client = SECEdgarClient(config_path)
        self.stock_fetcher = StockDataFetcher(config_path)
        self.insider_parser = InsiderTradingParser(config_path)
        
        # Get configuration
        self.symbols = self.config['data_collection']['stock_data']['symbols']
        self.start_date = self.config['data_collection']['start_date']
        self.end_date = self.config['data_collection']['end_date']
        
        logger.info("Data Collection Orchestrator initialized successfully")
    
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
    
    def collect_all_data(self) -> Dict[str, any]:
        """
        Collect all data sources for fraud detection
        
        Returns:
            Dictionary containing all collected data
        """
        try:
            logger.info("Starting comprehensive data collection...")
            
            results = {
                'collection_timestamp': datetime.now().isoformat(),
                'sec_filings': {},
                'stock_data': {},
                'insider_trading': {},
                'summary': {}
            }
            
            # Collect data for each symbol
            for symbol in self.symbols:
                logger.info(f"Collecting data for {symbol}...")
                
                # Get CIK for the symbol
                cik = self.sec_client.get_company_cik(symbol)
                if not cik:
                    logger.warning(f"Could not find CIK for {symbol}, skipping...")
                    continue
                
                # Collect SEC filings
                sec_data = self._collect_sec_filings(symbol, cik)
                results['sec_filings'][symbol] = sec_data
                
                # Collect stock data
                stock_data = self._collect_stock_data(symbol)
                results['stock_data'][symbol] = stock_data
                
                # Collect insider trading data
                insider_data = self._collect_insider_trading(symbol, cik)
                results['insider_trading'][symbol] = insider_data
            
            # Generate summary
            results['summary'] = self._generate_collection_summary(results)
            
            logger.info("Data collection completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"Error in data collection: {e}")
            return {}
    
    def _collect_sec_filings(self, symbol: str, cik: str) -> Dict:
        """
        Collect SEC filings for a symbol
        
        Args:
            symbol: Stock symbol
            cik: Company CIK
            
        Returns:
            Dictionary with SEC filing data
        """
        try:
            logger.info(f"Collecting SEC filings for {symbol}")
            
            filings_data = {
                'symbol': symbol,
                'cik': cik,
                'filings': {},
                'summary': {}
            }
            
            # Collect different types of filings
            form_types = ['10-K', '10-Q', '8-K']
            
            for form_type in form_types:
                filings = self.sec_client.get_company_filings(
                    cik, form_type, self.start_date, self.end_date
                )
                
                if filings:
                    filings_data['filings'][form_type] = filings
                    
                    # Download and save the most recent filing
                    latest_filing = filings[0]
                    content = self.sec_client.download_filing_document(
                        latest_filing['accession_number'], cik
                    )
                    
                    if content:
                        filepath = self.sec_client.save_filing_to_file(
                            content, latest_filing
                        )
                        filings_data['filings'][form_type + '_content'] = filepath
            
            # Generate summary
            total_filings = sum(len(filings) for filings in filings_data['filings'].values() 
                              if isinstance(filings, list))
            filings_data['summary'] = {
                'total_filings': total_filings,
                'form_types_collected': list(filings_data['filings'].keys())
            }
            
            return filings_data
            
        except Exception as e:
            logger.error(f"Error collecting SEC filings for {symbol}: {e}")
            return {}
    
    def _collect_stock_data(self, symbol: str) -> Dict:
        """
        Collect stock data for a symbol
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with stock data
        """
        try:
            logger.info(f"Collecting stock data for {symbol}")
            
            # Fetch stock data
            stock_data = self.stock_fetcher.fetch_stock_data(
                symbol, self.start_date, self.end_date
            )
            
            if stock_data is not None:
                # Detect anomalies
                stock_data_with_anomalies = self.stock_fetcher.detect_anomalies(
                    stock_data, method="zscore"
                )
                
                # Save data
                filepath = self.stock_fetcher.save_data(
                    stock_data_with_anomalies, symbol
                )
                
                return {
                    'symbol': symbol,
                    'data_points': len(stock_data),
                    'date_range': {
                        'start': stock_data['Date'].min().strftime('%Y-%m-%d'),
                        'end': stock_data['Date'].max().strftime('%Y-%m-%d')
                    },
                    'anomalies_detected': stock_data_with_anomalies['is_anomaly'].sum(),
                    'filepath': filepath,
                    'columns': list(stock_data.columns)
                }
            else:
                return {'symbol': symbol, 'error': 'Failed to fetch stock data'}
                
        except Exception as e:
            logger.error(f"Error collecting stock data for {symbol}: {e}")
            return {'symbol': symbol, 'error': str(e)}
    
    def _collect_insider_trading(self, symbol: str, cik: str) -> Dict:
        """
        Collect insider trading data for a symbol
        
        Args:
            symbol: Stock symbol
            cik: Company CIK
            
        Returns:
            Dictionary with insider trading data
        """
        try:
            logger.info(f"Collecting insider trading data for {symbol}")
            
            # Fetch insider trading data
            insider_data = self.insider_parser.get_insider_trading_data(
                cik, self.start_date, self.end_date
            )
            
            if insider_data:
                # Analyze patterns
                analysis = self.insider_parser.analyze_trading_patterns(insider_data)
                
                # Calculate risk score
                risk_score = self.insider_parser.calculate_risk_score(insider_data)
                
                # Save data
                filepath = self.insider_parser.save_insider_data(insider_data, cik)
                
                return {
                    'symbol': symbol,
                    'cik': cik,
                    'transactions': len(insider_data),
                    'analysis': analysis,
                    'risk_score': risk_score,
                    'filepath': filepath
                }
            else:
                return {
                    'symbol': symbol,
                    'cik': cik,
                    'transactions': 0,
                    'message': 'No insider trading data found'
                }
                
        except Exception as e:
            logger.error(f"Error collecting insider trading data for {symbol}: {e}")
            return {'symbol': symbol, 'error': str(e)}
    
    def _generate_collection_summary(self, results: Dict) -> Dict:
        """
        Generate summary of data collection results
        
        Args:
            results: Dictionary with all collected data
            
        Returns:
            Summary dictionary
        """
        try:
            summary = {
                'total_symbols_processed': len(self.symbols),
                'successful_collections': 0,
                'failed_collections': 0,
                'total_sec_filings': 0,
                'total_stock_data_points': 0,
                'total_insider_transactions': 0,
                'average_risk_score': 0.0,
                'collection_duration': 'N/A'
            }
            
            # Count successful collections
            for symbol in self.symbols:
                if symbol in results['stock_data'] and 'error' not in results['stock_data'][symbol]:
                    summary['successful_collections'] += 1
                else:
                    summary['failed_collections'] += 1
            
            # Count data points
            for symbol, data in results['sec_filings'].items():
                if 'summary' in data:
                    summary['total_sec_filings'] += data['summary'].get('total_filings', 0)
            
            for symbol, data in results['stock_data'].items():
                if 'data_points' in data:
                    summary['total_stock_data_points'] += data['data_points']
            
            for symbol, data in results['insider_trading'].items():
                if 'transactions' in data:
                    summary['total_insider_transactions'] += data['transactions']
            
            # Calculate average risk score
            risk_scores = [data.get('risk_score', 0) for data in results['insider_trading'].values() 
                          if 'risk_score' in data]
            if risk_scores:
                summary['average_risk_score'] = sum(risk_scores) / len(risk_scores)
            
            return summary
            
        except Exception as e:
            logger.error(f"Error generating collection summary: {e}")
            return {}
    
    def save_collection_report(self, results: Dict, 
                             output_dir: str = "data/collection_reports") -> str:
        """
        Save data collection report
        
        Args:
            results: Collection results dictionary
            output_dir: Output directory
            
        Returns:
            Path to saved report
        """
        try:
            # Create output directory
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            
            # Create filename
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"data_collection_report_{timestamp}.yaml"
            filepath = os.path.join(output_dir, filename)
            
            # Save report
            with open(filepath, 'w') as f:
                yaml.dump(results, f, default_flow_style=False, indent=2)
            
            logger.info(f"Collection report saved to: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error saving collection report: {e}")
            return ""


def main():
    """
    Example usage of DataCollectionOrchestrator
    """
    # Initialize orchestrator
    orchestrator = DataCollectionOrchestrator()
    
    print("Starting comprehensive data collection...")
    
    # Collect all data
    results = orchestrator.collect_all_data()
    
    if results:
        print("Data collection completed successfully!")
        print(f"Summary: {results['summary']}")
        
        # Save collection report
        report_path = orchestrator.save_collection_report(results)
        print(f"Collection report saved to: {report_path}")
    else:
        print("Data collection failed!")


if __name__ == "__main__":
    main()
