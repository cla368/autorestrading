"""
Autotrader strategy file. This is the ONLY file the agent modifies.

Start simple. Beat the existing Nunchi production strategies.
The agent should discover novel strategies, not just tune parameters.

Usage: imported by backtest.py — do not run directly.
"""

import numpy as np
import pandas as pd
from prepare import Signal, PortfolioState, BarData

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

LOOKBACK = 24
POSITION_SIZE_PCT = 0.10
STOP_LOSS_PCT = 0.03
TAKE_PROFIT_PCT = 0.06
MOMENTUM_THRESHOLD = 0.02
VOL_LOOKBACK = 48
TARGET_VOL = 0.015
ACTIVE_SYMBOLS = ["BTC", "ETH", "SOL"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def realized_vol(closes: np.ndarray, lookback: int) -> float:
    if len(closes) < lookback + 1:
        return TARGET_VOL
    log_rets = np.diff(np.log(closes[-lookback:]))
    return max(float(np.std(log_rets)), 1e-6)


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------

class Strategy:
    def __init__(self):
        self.entry_prices = {}

    def on_bar(self, bar_data: dict, portfolio: PortfolioState) -> list:
        signals = []
        equity = portfolio.equity if portfolio.equity > 0 else portfolio.cash

        for symbol in ACTIVE_SYMBOLS:
            if symbol not in bar_data:
                continue
            bd = bar_data[symbol]
            if len(bd.history) < LOOKBACK:
                continue

            closes_full = bd.history["close"].values
            closes = closes_full[-LOOKBACK:]
            returns = (closes[-1] - closes[0]) / closes[0]

            vol = realized_vol(closes_full, VOL_LOOKBACK)
            size_mult = float(np.clip(TARGET_VOL / vol, 0.3, 2.0))
            pos_pct = POSITION_SIZE_PCT * size_mult

            current_pos = portfolio.positions.get(symbol, 0.0)
            target_notional = current_pos

            if returns > MOMENTUM_THRESHOLD:
                target_notional = equity * pos_pct
            elif returns < -MOMENTUM_THRESHOLD:
                target_notional = -equity * pos_pct

            if current_pos != 0 and symbol in self.entry_prices:
                entry = self.entry_prices[symbol]
                if entry > 0:
                    pnl_pct = (bd.close - entry) / entry
                    if current_pos < 0:
                        pnl_pct = -pnl_pct
                    if pnl_pct < -STOP_LOSS_PCT or pnl_pct > TAKE_PROFIT_PCT:
                        target_notional = 0.0

            if abs(target_notional - current_pos) > 1.0:
                signals.append(Signal(symbol=symbol, target_position=target_notional))
                if target_notional != 0 and current_pos == 0:
                    self.entry_prices[symbol] = bd.close
                elif target_notional == 0:
                    self.entry_prices.pop(symbol, None)

        return signals
