#!/bin/bash
# Overnight BTC 1-minute data download script
# Downloads ALL available historical BTC/USD data from multiple exchanges

# Create tmux session for persistent download
tmux new-session -d -s btc_download

# Send commands to tmux session
tmux send-keys -t btc_download "cd /Users/avion/Documents.nosync/programming/deepLearning/delayedRewards" Enter
tmux send-keys -t btc_download "python btc_downloader.py --start 2010-01-01 --end 2025-07-14 --data_dir btc_minute_data > overnight_download.log 2>&1" Enter

echo "🚀 Started overnight BTC download in tmux session 'btc_download'"
echo "📊 Downloading: 1-minute BTC/USD & BTC/USDT data from 4 exchanges"
echo "📅 Date range: 2010-2025 (exchange-specific start dates)"
echo "💾 Output: btc_minute_data/ directory"
echo ""
echo "Monitor progress:"
echo "  tmux attach -t btc_download    # Attach to session"
echo "  tail -f overnight_download.log # Watch log file"
echo "  ls -la btc_minute_data/        # Check downloaded files"
echo ""
echo "Estimated download time: 6-12 hours for ~6M 1-minute candles"
echo "Data will be resumable if interrupted."