#!/usr/bin/env python3
"""Comprehensive BTC data downloader with resumable downloads"""
import ccxt
import pandas as pd
import numpy as np
import time
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
import logging
from typing import Dict, List, Optional, Tuple
import argparse

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)

class BTCDownloader:
    """Resumable BTC historical data downloader"""
    
    def __init__(self, data_dir: str = "btc_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        self.progress_file = self.data_dir / "download_progress.json"
        
        # BTC symbols to download - USD pairs only
        self.btc_symbols = ["BTC/USDT", "BTC/USD"]
        
        # Exchange configurations optimized for 1-minute data
        self.exchanges = {
            'binance': {'ratelimit': 1000, 'timeframes': ['1m'], 'start_date': '2017-08-17'},
            'kraken': {'ratelimit': 600, 'timeframes': ['1m'], 'start_date': '2013-10-01'}, 
            'coinbase': {'ratelimit': 800, 'timeframes': ['1m'], 'start_date': '2015-01-01'},
            'okx': {'ratelimit': 400, 'timeframes': ['1m'], 'start_date': '2014-01-01'},
        }
        
        # Download limits per exchange
        self.limit = 1000  # Max candles per request
        
    def load_progress(self) -> Dict:
        """Load download progress from file"""
        if self.progress_file.exists():
            with open(self.progress_file) as f:
                return json.load(f)
        return {}
    
    def save_progress(self, progress: Dict):
        """Save download progress to file"""
        with open(self.progress_file, 'w') as f:
            json.dump(progress, f, indent=2)
    
    def get_exchange_instance(self, exchange_name: str) -> ccxt.Exchange:
        """Get configured exchange instance"""
        try:
            exchange_class = getattr(ccxt, exchange_name)
            exchange = exchange_class({
                'rateLimit': self.exchanges[exchange_name]['ratelimit'],
                'enableRateLimit': True,
                'sandbox': False,
            })
            return exchange
        except Exception as e:
            logger.error(f"Failed to create {exchange_name}: {e}")
            return None
    
    def get_btc_symbols(self, exchange: ccxt.Exchange) -> List[str]:
        """Get available BTC symbols for exchange"""
        try:
            exchange.load_markets()
            available_symbols = []
            
            for symbol in self.btc_symbols:
                if symbol in exchange.symbols:
                    available_symbols.append(symbol)
            
            logger.info(f"{exchange.name}: Found {len(available_symbols)} BTC symbols")
            return available_symbols
        except Exception as e:
            logger.error(f"Failed to load symbols for {exchange.name}: {e}")
            return []
    
    def calculate_date_ranges(self, start_date: str, end_date: str, timeframe: str) -> List[Tuple[int, int]]:
        """Calculate date ranges for pagination"""
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        
        # Calculate chunk size based on timeframe
        timeframe_minutes = {
            '1m': 1, '5m': 5, '15m': 15, '30m': 30,
            '1h': 60, '4h': 240, '1d': 1440
        }
        
        minutes = timeframe_minutes.get(timeframe, 1)
        chunk_duration = timedelta(minutes=minutes * self.limit)
        
        ranges = []
        current_start = start_dt
        
        while current_start < end_dt:
            current_end = min(current_start + chunk_duration, end_dt)
            ranges.append((
                int(current_start.timestamp() * 1000),
                int(current_end.timestamp() * 1000)
            ))
            current_start = current_end
        
        return ranges
    
    def download_ohlcv_chunk(self, exchange: ccxt.Exchange, symbol: str, 
                           timeframe: str, since: int, limit: int) -> Optional[pd.DataFrame]:
        """Download single OHLCV chunk"""
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
            
            if not ohlcv:
                return None
                
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            return df
            
        except Exception as e:
            logger.warning(f"Failed to fetch {symbol} {timeframe} from {exchange.name}: {e}")
            return None
    
    def download_symbol_data(self, exchange_name: str, symbol: str, timeframe: str,
                           start_date: str, end_date: str) -> bool:
        """Download complete data for a symbol"""
        exchange = self.get_exchange_instance(exchange_name)
        if not exchange:
            return False
        
        # Check if symbol is available
        available_symbols = self.get_btc_symbols(exchange)
        if symbol not in available_symbols:
            logger.info(f"Symbol {symbol} not available on {exchange_name}")
            return False
        
        # Create output file path
        filename = f"{exchange_name}_{symbol.replace('/', '_').replace('-', '_')}_{timeframe}.csv"
        output_path = self.data_dir / filename
        
        # Load existing data if resuming
        existing_data = []
        last_timestamp = None
        
        if output_path.exists():
            try:
                existing_df = pd.read_csv(output_path, index_col=0, parse_dates=True)
                existing_data = [existing_df]
                last_timestamp = existing_df.index[-1]
                logger.info(f"Resuming {filename} from {last_timestamp}")
            except Exception as e:
                logger.warning(f"Failed to load existing data: {e}")
        
        # Calculate date ranges
        actual_start = start_date
        if last_timestamp:
            actual_start = (last_timestamp + timedelta(minutes=1)).strftime('%Y-%m-%d')
        
        date_ranges = self.calculate_date_ranges(actual_start, end_date, timeframe)
        
        if not date_ranges:
            logger.info(f"No new data to download for {filename}")
            return True
        
        logger.info(f"Downloading {len(date_ranges)} chunks for {filename}")
        
        # Download data in chunks
        new_data = []
        for i, (since, until) in enumerate(date_ranges):
            chunk_df = self.download_ohlcv_chunk(exchange, symbol, timeframe, since, self.limit)
            
            if chunk_df is not None and not chunk_df.empty:
                new_data.append(chunk_df)
                
            # Progress logging
            if (i + 1) % 10 == 0:
                logger.info(f"Downloaded {i+1}/{len(date_ranges)} chunks for {filename}")
            
            # Rate limiting
            time.sleep(exchange.rateLimit / 1000.0)
        
        # Combine and save data
        if new_data:
            all_data = existing_data + new_data
            combined_df = pd.concat(all_data, ignore_index=False)
            combined_df = combined_df.sort_index().drop_duplicates()
            
            # Save to CSV
            combined_df.to_csv(output_path)
            logger.info(f"✅ Saved {len(combined_df)} records to {filename}")
            
            return True
        else:
            logger.warning(f"No data downloaded for {filename}")
            return False
    
    def download_all_btc_data(self, start_date: str, end_date: str):
        """Download all BTC data across exchanges and timeframes"""
        progress = self.load_progress()
        
        total_tasks = 0
        completed_tasks = 0
        
        # Count total tasks using exchange-specific start dates
        for exchange_name in self.exchanges:
            exchange = self.get_exchange_instance(exchange_name)
            if exchange:
                symbols = self.get_btc_symbols(exchange)
                timeframes = self.exchanges[exchange_name]['timeframes']
                total_tasks += len(symbols) * len(timeframes)
        
        logger.info(f"Starting download: {total_tasks} total tasks")
        
        # Download data with exchange-specific start dates
        for exchange_name in self.exchanges:
            exchange = self.get_exchange_instance(exchange_name)
            if not exchange:
                continue
                
            symbols = self.get_btc_symbols(exchange)
            timeframes = self.exchanges[exchange_name]['timeframes']
            
            # Use exchange-specific start date for maximum history
            exchange_start = self.exchanges[exchange_name].get('start_date', start_date)
            actual_start = max(start_date, exchange_start) if start_date > exchange_start else exchange_start
            
            for symbol in symbols:
                for timeframe in timeframes:
                    task_key = f"{exchange_name}_{symbol}_{timeframe}"
                    
                    if progress.get(task_key) == 'completed':
                        completed_tasks += 1
                        logger.info(f"Skipping completed task: {task_key}")
                        continue
                    
                    logger.info(f"Downloading {task_key} from {actual_start} ({completed_tasks+1}/{total_tasks})")
                    
                    success = self.download_symbol_data(
                        exchange_name, symbol, timeframe, actual_start, end_date
                    )
                    
                    if success:
                        progress[task_key] = 'completed'
                        completed_tasks += 1
                    else:
                        progress[task_key] = 'failed'
                    
                    # Save progress after each task
                    self.save_progress(progress)
                    
                    logger.info(f"Progress: {completed_tasks}/{total_tasks} ({completed_tasks/total_tasks*100:.1f}%)")
        
        logger.info(f"🎉 Download completed! {completed_tasks}/{total_tasks} tasks successful")
    
    def create_unified_dataset(self, output_file: str = "unified_btc_dataset.csv"):
        """Create unified dataset from all downloaded files"""
        logger.info("Creating unified dataset...")
        
        csv_files = list(self.data_dir.glob("*.csv"))
        if not csv_files:
            logger.error("No CSV files found")
            return
        
        unified_data = []
        
        for csv_file in csv_files:
            if csv_file.name == output_file:
                continue
                
            try:
                df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
                
                # Add metadata
                parts = csv_file.stem.split('_')
                exchange = parts[0]
                symbol = '_'.join(parts[1:-1])
                timeframe = parts[-1]
                
                df['exchange'] = exchange
                df['symbol'] = symbol
                df['timeframe'] = timeframe
                
                unified_data.append(df)
                
            except Exception as e:
                logger.warning(f"Failed to load {csv_file}: {e}")
        
        if unified_data:
            final_df = pd.concat(unified_data, ignore_index=False)
            final_df = final_df.sort_index()
            
            output_path = self.data_dir / output_file
            final_df.to_csv(output_path)
            
            logger.info(f"✅ Unified dataset created: {output_path}")
            logger.info(f"   Records: {len(final_df):,}")
            logger.info(f"   Date range: {final_df.index.min()} to {final_df.index.max()}")
        else:
            logger.error("No data to unify")

def main():
    parser = argparse.ArgumentParser(description='BTC Historical Data Downloader')
    parser.add_argument('--start', default='2020-01-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', default=datetime.now().strftime('%Y-%m-%d'), help='End date (YYYY-MM-DD)')
    parser.add_argument('--data_dir', default='btc_data', help='Data directory')
    parser.add_argument('--unify', action='store_true', help='Create unified dataset')
    
    args = parser.parse_args()
    
    downloader = BTCDownloader(args.data_dir)
    
    if args.unify:
        downloader.create_unified_dataset()
    else:
        downloader.download_all_btc_data(args.start, args.end)

if __name__ == "__main__":
    main()