"""
SEC EDGAR API Client for Financial Fraud Detection

This module provides functionality to download and parse SEC filings
from the EDGAR database for financial fraud detection analysis.

Author: Financial Fraud Detection Team
Date: 2024
"""

import requests
import time
import logging
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import yaml
import os
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SECEdgarClient:
    """
    Client for interacting with SEC EDGAR API
    
    This class handles downloading SEC filings, parsing company information,
    and managing rate limits according to SEC guidelines.
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize SEC EDGAR client
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.base_url = self.config['data_collection']['sec_edgar']['base_url']
        self.user_agent = self.config['data_collection']['sec_edgar']['user_agent']
        self.rate_limit_delay = self.config['data_collection']['sec_edgar']['rate_limit_delay']
        
        # Setup session with proper headers
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': self.user_agent,
            'Accept': 'application/json',
            'Host': 'www.sec.gov'
        })
        
        logger.info("SEC EDGAR Client initialized successfully")
    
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
    
    def _rate_limit(self):
        """Apply rate limiting to respect SEC guidelines"""
        time.sleep(self.rate_limit_delay)
    
    def get_company_filings(self, cik: str, form_type: str = "10-K", 
                          start_date: Optional[str] = None, 
                          end_date: Optional[str] = None) -> List[Dict]:
        """
        Get company filings from SEC EDGAR
        
        Args:
            cik: Company CIK (Central Index Key)
            form_type: Type of filing (10-K, 10-Q, 8-K, etc.)
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            
        Returns:
            List of filing information dictionaries
        """
        try:
            # Construct API URL
            url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json"
            
            logger.info(f"Fetching filings for CIK: {cik}, Form: {form_type}")
            
            # Make request with rate limiting
            self._rate_limit()
            response = self.session.get(url)
            response.raise_for_status()
            
            data = response.json()
            
            # Extract relevant filings
            filings = []
            if 'filings' in data and 'recent' in data['filings']:
                recent_filings = data['filings']['recent']
                
                for i, form in enumerate(recent_filings.get('form', [])):
                    if form == form_type:
                        filing_info = {
                            'cik': cik,
                            'form_type': form,
                            'filing_date': recent_filings.get('filingDate', [])[i],
                            'accession_number': recent_filings.get('accessionNumber', [])[i],
                            'file_number': recent_filings.get('fileNumber', [])[i],
                            'report_date': recent_filings.get('reportDate', [])[i]
                        }
                        
                        # Filter by date range if specified
                        if start_date and filing_info['filing_date'] < start_date:
                            continue
                        if end_date and filing_info['filing_date'] > end_date:
                            continue
                            
                        filings.append(filing_info)
            
            logger.info(f"Found {len(filings)} {form_type} filings for CIK {cik}")
            return filings
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching filings for CIK {cik}: {e}")
            return []
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return []
    
    def download_filing_document(self, accession_number: str, 
                               cik: str) -> Optional[str]:
        """
        Download the actual filing document
        
        Args:
            accession_number: SEC accession number
            cik: Company CIK
            
        Returns:
            Filing document content as string, or None if failed
        """
        try:
            # Construct document URL
            # Format: https://www.sec.gov/Archives/edgar/data/{cik}/{accession_number}/{accession_number}.txt
            doc_url = f"{self.base_url}{cik}/{accession_number.replace('-', '')}/{accession_number}.txt"
            
            logger.info(f"Downloading document: {doc_url}")
            
            # Make request with rate limiting
            self._rate_limit()
            response = self.session.get(doc_url)
            response.raise_for_status()
            
            return response.text
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error downloading document {accession_number}: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error downloading document: {e}")
            return None
    
    def get_company_cik(self, ticker: str) -> Optional[str]:
        """
        Get CIK for a company ticker symbol
        
        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL')
            
        Returns:
            CIK string or None if not found
        """
        try:
            # Use SEC's company tickers endpoint
            url = "https://www.sec.gov/files/company_tickers.json"
            
            self._rate_limit()
            response = self.session.get(url)
            response.raise_for_status()
            
            data = response.json()
            
            # Search for ticker
            for entry in data.values():
                if entry.get('ticker', '').upper() == ticker.upper():
                    cik = str(entry.get('cik_str', ''))
                    logger.info(f"Found CIK {cik} for ticker {ticker}")
                    return cik.zfill(10)
            
            logger.warning(f"CIK not found for ticker {ticker}")
            return None
            
        except Exception as e:
            logger.error(f"Error getting CIK for ticker {ticker}: {e}")
            return None
    
    def save_filing_to_file(self, filing_content: str, 
                          filing_info: Dict, 
                          output_dir: str = "data/sec_filings") -> str:
        """
        Save filing content to file
        
        Args:
            filing_content: Filing document content
            filing_info: Filing information dictionary
            output_dir: Output directory path
            
        Returns:
            Path to saved file
        """
        try:
            # Create output directory if it doesn't exist
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            
            # Create filename
            cik = filing_info['cik']
            form_type = filing_info['form_type']
            filing_date = filing_info['filing_date']
            accession_number = filing_info['accession_number']
            
            filename = f"{cik}_{form_type}_{filing_date}_{accession_number}.txt"
            filepath = os.path.join(output_dir, filename)
            
            # Save content to file
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(filing_content)
            
            logger.info(f"Saved filing to: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error saving filing to file: {e}")
            return ""


def main():
    """
    Example usage of SECEdgarClient
    """
    # Initialize client
    client = SECEdgarClient()
    
    # Example: Get Apple's 10-K filings
    ticker = "AAPL"
    cik = client.get_company_cik(ticker)
    
    if cik:
        # Get recent 10-K filings
        filings = client.get_company_filings(cik, form_type="10-K")
        
        print(f"Found {len(filings)} 10-K filings for {ticker}")
        
        # Download and save the most recent filing
        if filings:
            latest_filing = filings[0]
            print(f"Downloading latest filing: {latest_filing['filing_date']}")
            
            content = client.download_filing_document(
                latest_filing['accession_number'], 
                cik
            )
            
            if content:
                filepath = client.save_filing_to_file(content, latest_filing)
                print(f"Filing saved to: {filepath}")
            else:
                print("Failed to download filing content")
    else:
        print(f"Could not find CIK for ticker: {ticker}")


if __name__ == "__main__":
    main()
