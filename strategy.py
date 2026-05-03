"""
Autotrader strategy: momentum + RSI + inverse-vol position sizing.
"""

import numpy as np
import pandas as pd
from prepare import Signal, PortfolioState, BarData

LOOKBACK = 4
RSI_LEN = 3
ATR_LB = 4
TARGET_VOL_PCT = 0.0076
POSITION_BASE_PCT = 0.0235
POSITION_MAX_PCT = 0.0172
STOP_LOSS_PCT = 0.080
TAKE_PROFIT_PCT = 0.0026
MOMENTUM_THRESHOLD = 0.0
RSI_LONG = 50
RSI_SHORT = 50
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


def atr_pct(highs, lows, closes, n):
    if len(closes) < n + 1:
        return TARGET_VOL_PCT
    tr = np.maximum.reduce([
        highs[1:] - lows[1:],
        np.abs(highs[1:] - closes[:-1]),
        np.abs(lows[1:] - closes[:-1]),
    ])
    return float(np.mean(tr[-n:])) / float(closes[-1])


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
            need = max(LOOKBACK, RSI_LEN + 1, ATR_LB + 1)
            if len(bd.history) < need:
                continue

            closes_full = bd.history["close"].values
            highs_full = bd.history["high"].values
            lows_full = bd.history["low"].values
            sym_lb = {"BTC": 5, "ETH": 4, "SOL": 4}.get(symbol, LOOKBACK)
            closes = closes_full[-sym_lb:]
            returns = (closes[-1] - closes[0]) / closes[0]
            sym_rsilen = {"BTC": 4, "ETH": 3, "SOL": 3}.get(symbol, RSI_LEN)
            r = rsi(closes_full, sym_rsilen)
            sym_atr_lb = {"BTC": 8, "ETH": 2, "SOL": 3}.get(symbol, ATR_LB)
            atrp = atr_pct(highs_full, lows_full, closes_full, sym_atr_lb)
            funding = bd.funding_rate

            # Inverse-vol size: target same risk per trade across regimes
            size_mult = TARGET_VOL_PCT / max(atrp, 1e-6)
            size_mult = float(np.clip(size_mult, 0.25, 2.0))
            pos_pct = min(POSITION_BASE_PCT * size_mult, POSITION_MAX_PCT)

            current_pos = portfolio.positions.get(symbol, 0.0)
            target_notional = current_pos

            # Slight pos boost when funding favorable (per-symbol)
            sym_boost_l = {"BTC": 1.0, "ETH": 1.0, "SOL": 1.22}.get(symbol, 1.0)
            sym_boost_s = {"BTC": 1.0, "ETH": 1.0, "SOL": 1.22}.get(symbol, 1.0)
            f_long_mult = sym_boost_l if funding < -0.0001 else 1.0
            f_short_mult = sym_boost_s if funding > 0.0001 else 1.0
            if returns > MOMENTUM_THRESHOLD and r >= RSI_LONG:
                target_notional = equity * pos_pct * f_long_mult
            elif returns < -MOMENTUM_THRESHOLD and r <= RSI_SHORT:
                target_notional = -equity * pos_pct * f_short_mult

            if current_pos != 0 and symbol in self.entry_prices:
                entry = self.entry_prices[symbol]
                if entry > 0:
                    pnl_pct = (bd.close - entry) / entry
                    if current_pos < 0:
                        pnl_pct = -pnl_pct
                    mom_flipped = (current_pos > 0 and returns < 0) or (current_pos < 0 and returns > 0)
                    sym_tp = {"BTC": 0.00238, "ETH": 0.00287, "SOL": 0.0032}.get(symbol, TAKE_PROFIT_PCT)
                    if (pnl_pct < -STOP_LOSS_PCT
                        or pnl_pct > sym_tp
                        or (mom_flipped and pnl_pct > 0.0008)):
                        target_notional = 0.0

            min_change = max(410.0, 0.34 * abs(current_pos))
            if abs(target_notional - current_pos) > min_change:
                signals.append(Signal(symbol=symbol, target_position=target_notional))
                if target_notional != 0 and current_pos == 0:
                    self.entry_prices[symbol] = bd.close
                elif target_notional == 0:
                    self.entry_prices.pop(symbol, None)

        return signals
