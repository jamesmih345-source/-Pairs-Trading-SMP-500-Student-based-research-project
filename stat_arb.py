"""
Pairs Trading Strategy: S&P 500 vs Equal-Weight S&P 500 (RSP)
"""
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# 1. Download data
# ----------------------------
print("Downloading data...")
tickers = ["^GSPC", "RSP"]
start_date = "2015-01-01"
end_date = "2025-06-25"

data = yf.download(tickers, start=start_date, end=end_date)

# Flatten the MultiIndex columns into plain strings like "Close_^GSPC"
data.columns = ['_'.join(col).strip() for col in data.columns.values]

# Grab only the "Close" prices using exact column names
gspc_col = "Close_" + tickers[0]   # "Close_^GSPC"
rsp_col   = "Close_" + tickers[1]   # "Close_RSP"

data = data[[gspc_col, rsp_col]].copy()
data.columns = ["GSPC", "RSP"]

data.dropna(inplace=True)
print(f"Data downloaded: {len(data)} trading days from {data.index[0].date()} to {data.index[-1].date()}")

# ----------------------------
# 2. Spread and Z‑Score
# ----------------------------
data['spread'] = data['GSPC'] / data['RSP']

window = 20
data['spread_mean'] = data['spread'].rolling(window).mean()
data['spread_std']  = data['spread'].rolling(window).std()
data['z_score']     = (data['spread'] - data['spread_mean']) / data['spread_std']

# ----------------------------
# 3. Signals (no look‑ahead bias)
# ----------------------------
data['z_lag'] = data['z_score'].shift(1)

position = 0
positions = []

for i in range(len(data)):
    if i < window:
        positions.append(0)
        continue
    z = data['z_lag'].iloc[i]
    if z > 2.0:
        position = -1
    elif z < -2.0:
        position = 1
    elif -1.0 < z < 1.0:
        position = 0
    positions.append(position)

data['position'] = positions

# ----------------------------
# 4. Daily returns
# ----------------------------
data['ret_GSPC'] = data['GSPC'].pct_change()
data['ret_RSP']  = data['RSP'].pct_change()

data['strategy_ret'] = data['position'] * (data['ret_GSPC'] - data['ret_RSP'])
data['buyhold_ret']  = data['ret_GSPC']

data.dropna(inplace=True)

# ----------------------------
# 5. Cumulative returns & stats
# ----------------------------
data['cum_strategy'] = (1 + data['strategy_ret']).cumprod()
data['cum_buyhold']  = (1 + data['buyhold_ret']).cumprod()

final_strategy = data['cum_strategy'].iloc[-1]
final_buyhold  = data['cum_buyhold'].iloc[-1]

print("\n--- Performance Summary ---")
print(f"Strategy Total Return: {(final_strategy - 1) * 100:.2f}%")
print(f"Buy & Hold Total Return: {(final_buyhold - 1) * 100:.2f}%")
print(f"Strategy Sharpe Ratio: {(data['strategy_ret'].mean() / data['strategy_ret'].std()) * np.sqrt(252):.3f}")
print(f"Buy & Hold Sharpe Ratio: {(data['buyhold_ret'].mean() / data['buyhold_ret'].std()) * np.sqrt(252):.3f}")

# ----------------------------
# 6. Plot
# ----------------------------
plt.figure(figsize=(12, 6))
plt.plot(data.index, data['cum_strategy'], label='Pairs Trading Strategy', linewidth=2)
plt.plot(data.index, data['cum_buyhold'], label='Buy & Hold S&P 500', linewidth=2)
plt.title('Statistical Arbitrage: S&P 500 vs Equal-Weight S&P 500 (RSP)', fontsize=14)
plt.xlabel('Date')
plt.ylabel('Cumulative Return (Start = 1)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('stat_arb_strategy.png', dpi=150)
plt.show()
print("\nChart saved as 'stat_arb_strategy.png'")