"""
Autotrader strategy: baseline momentum + RSI confirmation.
"""

import numpy as np
import pandas as pd
from prepare import Signal, PortfolioState, BarData

LOOKBACK = 16
RSI_LEN = 14
POSITION_SIZE_PCT = 0.015
STOP_LOSS_PCT = 0.15
TAKE_PROFIT_PCT = 0.02
MOMENTUM_THRESHOLD = 0.010
RSI_LONG = 55
RSI_SHORT = 45
ACTIVE_SYMBOLS = ["BTC", "ETH", "SOL"]


def rsi(closes, n):
    diff = np.diff(closes)
    if len(diff) < n:
        return 50.0
    ups = np.where(diff > 0, diff, 0.0)
    downs = np.where(diff < 0, -diff, 0.0)
    avg_up = np.mean(ups[-n:])
    avg_dn = np.mean(downs[-n:])
    if avg_dn == 0:
        return 100.0
    rs = avg_up / avg_dn
    return 100.0 - 100.0 / (1.0 + rs)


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
            if len(bd.history) < max(LOOKBACK, RSI_LEN + 1):
                continue

            closes_full = bd.history["close"].values
            closes = closes_full[-LOOKBACK:]
            returns = (closes[-1] - closes[0]) / closes[0]
            r = rsi(closes_full, RSI_LEN)

            current_pos = portfolio.positions.get(symbol, 0.0)
            target_notional = current_pos

            if returns > MOMENTUM_THRESHOLD and r >= RSI_LONG:
                target_notional = equity * POSITION_SIZE_PCT
            elif returns < -MOMENTUM_THRESHOLD and r <= RSI_SHORT:
                target_notional = -equity * POSITION_SIZE_PCT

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
