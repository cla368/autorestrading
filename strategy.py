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

LOOKBACK = 8
POSITION_SIZE_PCT = 0.10
STOP_LOSS_PCT = 0.03
TAKE_PROFIT_PCT = 0.06
MOMENTUM_THRESHOLD = 0.02
ACTIVE_SYMBOLS = ["BTC", "ETH", "SOL"]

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

            closes = bd.history["close"].values[-LOOKBACK:]
            returns = (closes[-1] - closes[0]) / closes[0]

            # Vol-scaled sizing: target inverse of recent realized vol
            vol_window = bd.history["close"].values[-48:] if len(bd.history) >= 48 else closes
            log_rets = np.diff(np.log(vol_window))
            vol = np.std(log_rets) if len(log_rets) > 1 else 0.01
            vol_target = 0.01  # target 1% per-bar vol contribution
            size_mult = np.clip(vol_target / max(vol, 1e-6), 0.5, 2.0)

            # Funding overlay: bias size when funding favors our side
            funding = bd.funding_rate
            current_pos = portfolio.positions.get(symbol, 0.0)
            target_notional = current_pos
            base_size = equity * POSITION_SIZE_PCT * size_mult

            if returns > MOMENTUM_THRESHOLD:
                # Long: pay funding when positive, get paid when negative
                fund_mult = 1.0 - 200.0 * funding  # +50bp funding => 0x; -50bp => 2x
                fund_mult = float(np.clip(fund_mult, 0.5, 1.5))
                target_notional = base_size * fund_mult
            elif returns < -MOMENTUM_THRESHOLD:
                # Short: get paid funding when positive, pay when negative
                fund_mult = 1.0 + 200.0 * funding
                fund_mult = float(np.clip(fund_mult, 0.5, 1.5))
                target_notional = -base_size * fund_mult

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
