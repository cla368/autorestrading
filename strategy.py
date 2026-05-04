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

LOOKBACK = 2
POSITION_SIZE_PCT = 0.032
LONG_SIZE_MULT = 1.0
SHORT_SIZE_MULT = 1.0
STOP_LOSS_PCT = 0.03
TAKE_PROFIT_PCT = 0.00276
TP_LONG_MULT = 1.0
TP_SHORT_MULT = 1.0
MOMENTUM_THRESHOLD = 0.00050
SYMBOL_MOM_MULT = {"BTC": 1.10, "ETH": 1.65, "SOL": 0.87}
VOL_LOOKBACK = 73
TARGET_VOL = 0.00416
EMA_FAST = 1
EMA_SLOW = 2
RSI_PERIOD = 2
RSI_BULL = 68
RSI_BEAR = 46
SYMBOL_RSI_BULL = {"BTC": 81, "ETH": 70, "SOL": 77}
SYMBOL_RSI_BEAR = {"BTC": 44, "ETH": 13, "SOL": 46}
MACD_FAST = 1
MACD_SLOW = 6
MACD_SIGNAL = 3
BB_PERIOD = 18
BB_STD = 2.0
FUNDING_THRESHOLD = 0.000029
FUNDING_LONG_THRESHOLD = 0.000028
FUNDING_SHORT_THRESHOLD = 0.000029
SYMBOL_FUND_MULT = {"BTC": 1.18, "ETH": 0.55, "SOL": 1.0}
SYMBOL_FUND_LONG_MULT = {"BTC": 1.0, "ETH": 0.65, "SOL": 1.0}
SYMBOL_FUND_SHORT_MULT = {"BTC": 1.0, "ETH": 1.0, "SOL": 1.0}
BTC_LEAD_LOOKBACK = 2
BTC_OPPOSE_THRESHOLD = 0.028
STOCH_PERIOD = 23
STOCH_BULL = 54
STOCH_BEAR = 38
SYMBOL_STOCH_BULL = {"BTC": 54, "ETH": 54, "SOL": 58}
SYMBOL_STOCH_BEAR = {"BTC": 35, "ETH": 38, "SOL": 37}
MIN_VOTES = 3  # out of 5 signals
MIN_VOTES_LONG = 3
MIN_VOTES_SHORT = 3
COOLDOWN_BARS = 1
ATR_LOOKBACK = 24
ATR_STOP_MULT = 5.5
ACTIVE_SYMBOLS = ["BTC", "ETH", "SOL"]
SYMBOL_WEIGHTS = {"BTC": 0.46, "ETH": 0.60, "SOL": 0.89}
SYMBOL_TP = {"BTC": 0.45, "ETH": 0.68, "SOL": 0.72}
PYRAMID_THRESHOLD = 0.008
PYRAMID_SIZE = 0.5
TRAIL_STOP_PCT = 0.002  # exit if pnl pulls back this far from peak
MAX_HOLD_BARS = 24  # force exit after this many bars in a position
HOUR_FILTER_LOW = 0
HOUR_FILTER_HIGH = 23
FUND_OPPOSE_LONG = 0.00014
FUND_OPPOSE_SHORT = 0.0001
SYMBOL_FOL_MULT = {"BTC": 0.5, "ETH": 1.0, "SOL": 1.0}
SYMBOL_FOS_MULT = {"BTC": 1.0, "ETH": 1.0, "SOL": 1.0}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def realized_vol(closes: np.ndarray, lookback: int) -> float:
    if len(closes) < lookback + 1:
        return TARGET_VOL
    log_rets = np.diff(np.log(closes[-lookback:]))
    return max(float(np.std(log_rets)), 1e-6)


def ema(values: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1)
    out = np.empty_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out


def macd_hist(closes: np.ndarray) -> float:
    n_window = MACD_SLOW + MACD_SIGNAL + 5
    if len(closes) < n_window:
        return 0.0
    seg = closes[-n_window:]
    ema_f = ema(seg, MACD_FAST)
    ema_s = ema(seg, MACD_SLOW)
    macd_line = ema_f - ema_s
    signal_line = ema(macd_line, MACD_SIGNAL)
    return float(macd_line[-1] - signal_line[-1])


def bb_position(closes: np.ndarray, period: int, n_std: float) -> float:
    """Returns position within Bollinger band: -1 = at lower, +1 = at upper, 0 = center."""
    if len(closes) < period:
        return 0.0
    seg = closes[-period:]
    mid = float(np.mean(seg))
    std = float(np.std(seg))
    if std < 1e-12:
        return 0.0
    return (closes[-1] - mid) / (n_std * std)


def atr_pct(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, n: int) -> float:
    if len(closes) < n + 1:
        return 0.01
    tr = np.maximum.reduce([
        highs[1:] - lows[1:],
        np.abs(highs[1:] - closes[:-1]),
        np.abs(lows[1:] - closes[:-1]),
    ])
    return float(np.mean(tr[-n:])) / float(closes[-1])


def stoch_k(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int) -> float:
    if len(closes) < period:
        return 50.0
    h = float(np.max(highs[-period:]))
    l = float(np.min(lows[-period:]))
    if h - l < 1e-12:
        return 50.0
    return 100.0 * (closes[-1] - l) / (h - l)


def rsi(closes: np.ndarray, period: int) -> float:
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(closes[-(period + 1):])
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(np.mean(gains))
    avg_loss = float(np.mean(losses))
    if avg_loss < 1e-12:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------

class Strategy:
    def __init__(self):
        self.entry_prices = {}
        self.entry_bar = {}
        self.exit_bar = {}
        self.bar_count = 0
        self.peak_equity = 100000.0
        self.peak_pnl = {}

    def on_bar(self, bar_data: dict, portfolio: PortfolioState) -> list:
        signals = []
        equity = portfolio.equity if portfolio.equity > 0 else portfolio.cash
        self.bar_count += 1
        self.peak_equity = max(self.peak_equity, equity)
        current_dd = (self.peak_equity - equity) / self.peak_equity
        dd_scale = 1.0

        # Compute BTC lead-lag context once per bar
        btc_mom = 0.0
        if "BTC" in bar_data and len(bar_data["BTC"].history) >= BTC_LEAD_LOOKBACK + 1:
            btc_closes = bar_data["BTC"].history["close"].values
            btc_mom = (btc_closes[-1] - btc_closes[-BTC_LEAD_LOOKBACK]) / btc_closes[-BTC_LEAD_LOOKBACK]

        for symbol in ACTIVE_SYMBOLS:
            if symbol not in bar_data:
                continue
            bd = bar_data[symbol]
            if len(bd.history) < LOOKBACK:
                continue

            closes_full = bd.history["close"].values
            highs_full = bd.history["high"].values
            lows_full = bd.history["low"].values
            closes = closes_full[-LOOKBACK:]
            returns = (closes[-1] - closes[0]) / closes[0]

            atrp = atr_pct(highs_full, lows_full, closes_full, ATR_LOOKBACK)
            atr_stop = ATR_STOP_MULT * atrp
            vol = realized_vol(closes_full, VOL_LOOKBACK)
            size_mult = float(np.clip(TARGET_VOL / vol, 0.3, 2.0))
            sym_weight = SYMBOL_WEIGHTS.get(symbol, 1.0)
            pos_pct = POSITION_SIZE_PCT * size_mult * sym_weight * dd_scale

            ema_window = closes_full[-(EMA_SLOW + 10):]
            ema_f = ema(ema_window, EMA_FAST)[-1]
            ema_s = ema(ema_window, EMA_SLOW)[-1]
            ema_bull = ema_f > ema_s
            ema_bear = ema_f < ema_s

            r = rsi(closes_full, RSI_PERIOD)
            rsi_bull = r > SYMBOL_RSI_BULL.get(symbol, RSI_BULL)
            rsi_bear = r < SYMBOL_RSI_BEAR.get(symbol, RSI_BEAR)

            mh = macd_hist(closes_full)
            macd_bull = mh > 0
            macd_bear = mh < 0

            sk = stoch_k(highs_full, lows_full, closes_full, STOCH_PERIOD)
            stoch_bull = sk > SYMBOL_STOCH_BULL.get(symbol, STOCH_BULL)
            stoch_bear = sk < SYMBOL_STOCH_BEAR.get(symbol, STOCH_BEAR)

            mom_thresh_eff = MOMENTUM_THRESHOLD * SYMBOL_MOM_MULT.get(symbol, 1.0)
            mom_bull = returns > mom_thresh_eff
            mom_bear = returns < -mom_thresh_eff
            # Funding carry: shorts get paid when funding > 0
            funding = float(bd.history["funding_rate"].values[-1]) if "funding_rate" in bd.history.columns else 0.0
            fund_mult = SYMBOL_FUND_MULT.get(symbol, 1.0)
            fund_short = funding > FUNDING_SHORT_THRESHOLD * fund_mult * SYMBOL_FUND_SHORT_MULT.get(symbol, 1.0)
            fund_long = funding < -FUNDING_LONG_THRESHOLD * fund_mult * SYMBOL_FUND_LONG_MULT.get(symbol, 1.0)
            bull_votes = (int(mom_bull) + int(ema_bull) + int(rsi_bull)
                          + int(macd_bull) + int(stoch_bull) + int(fund_long))
            bear_votes = (int(mom_bear) + int(ema_bear) + int(rsi_bear)
                          + int(macd_bear) + int(stoch_bear) + int(fund_short))

            current_pos = portfolio.positions.get(symbol, 0.0)
            target_notional = current_pos
            in_cooldown = (self.bar_count - self.exit_bar.get(symbol, -10**9)) < COOLDOWN_BARS

            want_long = bull_votes >= MIN_VOTES_LONG and bear_votes < MIN_VOTES_LONG
            want_short = bear_votes >= MIN_VOTES_SHORT and bull_votes < MIN_VOTES_SHORT
            # Carry-side filter: skip if funding strongly opposes
            if funding > FUND_OPPOSE_LONG * SYMBOL_FOL_MULT.get(symbol, 1.0):
                want_long = False
            if funding < -FUND_OPPOSE_SHORT * SYMBOL_FOS_MULT.get(symbol, 1.0):
                want_short = False
            if len(closes_full) > 200:
                long_vol = realized_vol(closes_full[:-50], 150)
                if vol > 3.0 * long_vol:
                    want_long = False
                    want_short = False
            # Time-of-day filter: skip dead Asian hours (UTC 0-7)
            hour = (bd.timestamp // 3600000) % 24 if bd.timestamp > 0 else 12
            if hour < HOUR_FILTER_LOW or hour > HOUR_FILTER_HIGH:
                want_long = False
                want_short = False
            # Flips (long<->short): allowed any time the signal flips.
            # Fresh entries from flat: blocked during cooldown.
            if want_long and (current_pos < 0 or (current_pos == 0 and not in_cooldown)):
                target_notional = equity * pos_pct * LONG_SIZE_MULT
            elif want_short and (current_pos > 0 or (current_pos == 0 and not in_cooldown)):
                target_notional = -equity * pos_pct * SHORT_SIZE_MULT

            if current_pos != 0 and symbol in self.entry_prices:
                entry = self.entry_prices[symbol]
                if entry > 0:
                    pnl_pct = (bd.close - entry) / entry
                    if current_pos < 0:
                        pnl_pct = -pnl_pct
                    self.peak_pnl[symbol] = max(self.peak_pnl.get(symbol, 0.0), pnl_pct)
                    drawdown_from_peak = self.peak_pnl[symbol] - pnl_pct
                    tp_active = TAKE_PROFIT_PCT * (TP_LONG_MULT if current_pos > 0 else TP_SHORT_MULT) * SYMBOL_TP.get(symbol, 1.0)
                    trail_hit = self.peak_pnl[symbol] > tp_active and drawdown_from_peak > TRAIL_STOP_PCT
                    held_bars = self.bar_count - self.entry_bar.get(symbol, self.bar_count)
                    timeout_hit = held_bars >= MAX_HOLD_BARS
                    if pnl_pct < -atr_stop or pnl_pct > tp_active or trail_hit or timeout_hit:
                        target_notional = 0.0

            if abs(target_notional - current_pos) > 1.0:
                signals.append(Signal(symbol=symbol, target_position=target_notional))
                if target_notional != 0 and current_pos == 0:
                    self.entry_prices[symbol] = bd.close
                    self.entry_bar[symbol] = self.bar_count
                elif target_notional == 0:
                    self.entry_prices.pop(symbol, None)
                    self.peak_pnl.pop(symbol, None)
                    self.exit_bar[symbol] = self.bar_count

        return signals
