[README.md](https://github.com/user-attachments/files/36924737/README.md)
# MIA — Market Intelligence Academy

A browser-deployable, educational historical-market dashboard.

## Features
- Public historical price data through Yahoo Finance (`yfinance`)
- Candlestick charts and EMA/RSI/ATR calculations
- Simplified candlestick geometry labels
- Chronological train/test machine-learning classroom experiment
- No broker connection, order placement, trade alerts, or live execution

## Run locally or in a hosted Python environment
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy without installing software
1. Create a GitHub repository and upload `app.py` and `requirements.txt`.
2. Open https://share.streamlit.io/ and sign in.
3. Select your repository, branch, and `app.py`.
4. Deploy the app.

Free hosting availability and resource limits can change. Public market data may be delayed, incomplete, or subject to provider limits.

## Important
The model's classification accuracy is not a trading win rate and does not establish profitability. Do not use this educational app to make financial decisions. The app intentionally has no MT5 or brokerage execution integration.
