#!/usr/bin/env python3

import pandas as pd
import requests
from datetime import datetime
import time
import os
import argparse


def download_binance_data(symbol, start_date="2018-01-01", end_date=None):
    """Download OHLCV data from Binance API"""

    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    # Convert dates to timestamps
    start_ts = int(datetime.strptime(start_date, "%Y-%m-%d").timestamp() * 1000)
    end_ts = int(datetime.strptime(end_date, "%Y-%m-%d").timestamp() * 1000)

    base_url = "https://api.binance.com/api/v3/klines"
    all_data = []

    current_start = start_ts
    interval = "1m"

    while current_start < end_ts:
        # Calculate end time for this batch (max 1000 records per request)
        batch_end = min(
            current_start + (1000 * 60 * 1000), end_ts
        )  # 1000 minutes in milliseconds

        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_start,
            "endTime": batch_end,
            "limit": 1000,
        }

        try:
            response = requests.get(base_url, params=params)
            response.raise_for_status()

            data = response.json()
            if not data:
                break

            all_data.extend(data)
            current_start = int(data[-1][0]) + 60000  # Move to next minute

            time.sleep(0.1)  # Rate limiting

        except requests.RequestException as e:
            time.sleep(5)
            continue

    # Convert to DataFrame
    df = pd.DataFrame(
        all_data,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_asset_volume",
            "number_of_trades",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
            "ignore",
        ],
    )

    # Convert timestamp to datetime
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

    # Convert numeric columns
    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_asset_volume",
        "taker_buy_base_asset_volume",
        "taker_buy_quote_asset_volume",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col])

    return df


def format_for_training(df, symbol):
    """Format data to match existing training data format"""

    # Match the ethusdt_training_data_full.csv format
    formatted_df = pd.DataFrame(
        {
            "open_time": df["timestamp"],
            "open": df["open"],
            "high": df["high"],
            "low": df["low"],
            "close": df["close"],
            "volume": df["volume"],
            "close_time": df["close_time"].apply(
                lambda x: pd.to_datetime(int(x), unit="ms")
            ),
            "quote_asset_volume": df["quote_asset_volume"],
            "number_of_trades": df["number_of_trades"],
            "taker_buy_base_asset_volume": df["taker_buy_base_asset_volume"],
            "taker_buy_quote_asset_volume": df["taker_buy_quote_asset_volume"],
            "ignore": df["ignore"],
        }
    )

    return formatted_df


def get_symbol_info(symbol):
    """Get symbol information from Binance"""
    try:
        url = "https://api.binance.com/api/v3/exchangeInfo"
        response = requests.get(url)
        data = response.json()

        for s in data["symbols"]:
            if s["symbol"] == symbol:
                return s
        return None
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Download crypto data from Binance")
    parser.add_argument(
        "--symbol", default="DOGEUSDT", help="Trading symbol (default: DOGEUSDT)"
    )
    parser.add_argument(
        "--output", default="data/raw", help="Output directory (default: data/raw)"
    )
    parser.add_argument(
        "--start-date", default="2021-01-01", help="Start date (default: 2021-01-01)"
    )
    parser.add_argument("--end-date", help="End date (default: today)")

    args = parser.parse_args()

    symbol = args.symbol
    output_dir = args.output

    os.makedirs(output_dir, exist_ok=True)

    symbol_info = get_symbol_info(symbol)

    if symbol_info and symbol_info["status"] == "TRADING":
        data = download_binance_data(
            symbol, start_date=args.start_date, end_date=args.end_date
        )
        formatted = format_for_training(
            data, symbol.replace("USDT", "").replace("BTC", "")
        )

        output_file = os.path.join(output_dir, f"{symbol.lower()}_training_data.csv")
        formatted.to_csv(output_file, index=False)
    else:
        fallback_symbol = (
            symbol.replace("USDT", "BTC")
            if "USDT" in symbol
            else symbol.replace("BTC", "USDT")
        )

        data = download_binance_data(
            fallback_symbol, start_date=args.start_date, end_date=args.end_date
        )
        formatted = format_for_training(
            data, fallback_symbol.replace("USDT", "").replace("BTC", "")
        )

        output_file = os.path.join(
            output_dir, f"{fallback_symbol.lower()}_training_data.csv"
        )
        formatted.to_csv(output_file, index=False)


if __name__ == "__main__":
    main()
