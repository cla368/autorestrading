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

LOOKBACK = 4
POSITION_SIZE_PCT = 0.090
STOP_LOSS_PCT = 0.03
TAKE_PROFIT_PCT = 0.006
MOMENTUM_THRESHOLD = 0.0
VOL_LOOKBACK = 32
TARGET_VOL = 0.001
EMA_FAST = 1
EMA_SLOW = 4
RSI_PERIOD = 2
RSI_BULL = 50
RSI_BEAR = 50
MACD_FAST = 4
MACD_SLOW = 9
MACD_SIGNAL = 2
BB_PERIOD = 22
BB_STD = 2.0
FUNDING_THRESHOLD = 0.0002
BTC_LEAD_LOOKBACK = 4
BTC_OPPOSE_THRESHOLD = 0.028
STOCH_PERIOD = 8
STOCH_BULL = 52
STOCH_BEAR = 48
MIN_VOTES = 4  # out of 7 signals
COOLDOWN_BARS = 4
ATR_LOOKBACK = 24
ATR_STOP_MULT = 10.0
ACTIVE_SYMBOLS = ["BTC", "ETH", "SOL"]
SYMBOL_WEIGHTS = {"BTC": 1.2, "ETH": 1.0, "SOL": 0.8}
DD_REDUCE_THRESHOLD = 0.02
DD_REDUCE_SCALE = 0.5
PYRAMID_THRESHOLD = 0.008
PYRAMID_SIZE = 0.5
SLOPE_LOOKBACK = 6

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
        self.exit_bar = {}
        self.bar_count = 0
        self.peak_equity = 100000.0

    def on_bar(self, bar_data: dict, portfolio: PortfolioState) -> list:
        signals = []
        equity = portfolio.equity if portfolio.equity > 0 else portfolio.cash
        self.bar_count += 1
        self.peak_equity = max(self.peak_equity, equity)
        current_dd = (self.peak_equity - equity) / self.peak_equity
        dd_scale = DD_REDUCE_SCALE if current_dd > DD_REDUCE_THRESHOLD else 1.0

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
            rsi_bull = r > RSI_BULL
            rsi_bear = r < RSI_BEAR

            mh = macd_hist(closes_full)
            macd_bull = mh > 0
            macd_bear = mh < 0

            bbp = bb_position(closes_full, BB_PERIOD, BB_STD)
            bb_bull = bbp > 0
            bb_bear = bbp < 0

            # Slope signal: trend direction over SLOPE_LOOKBACK bars
            slope_bull = False
            slope_bear = False
            if len(closes_full) >= SLOPE_LOOKBACK + EMA_SLOW + 10:
                slope_window = ema(closes_full[-(SLOPE_LOOKBACK + EMA_SLOW + 10):], EMA_SLOW)
                slope_bull = slope_window[-1] > slope_window[-SLOPE_LOOKBACK]
                slope_bear = slope_window[-1] < slope_window[-SLOPE_LOOKBACK]

            sk = stoch_k(highs_full, lows_full, closes_full, STOCH_PERIOD)
            stoch_bull = sk > STOCH_BULL
            stoch_bear = sk < STOCH_BEAR

            # Funding signal: longs when funding < 0 (longs get paid), shorts when > 0
            funding = bd.funding_rate
            fund_bull = funding < -FUNDING_THRESHOLD
            fund_bear = funding > FUNDING_THRESHOLD

            mom_bull = returns > MOMENTUM_THRESHOLD
            mom_bear = returns < -MOMENTUM_THRESHOLD
            bull_votes = (int(mom_bull) + int(ema_bull) + int(rsi_bull)
                          + int(macd_bull) + int(bb_bull) + int(fund_bull) + int(stoch_bull)
                          + int(slope_bull))
            bear_votes = (int(mom_bear) + int(ema_bear) + int(rsi_bear)
                          + int(macd_bear) + int(bb_bear) + int(fund_bear) + int(stoch_bear)
                          + int(slope_bear))

            current_pos = portfolio.positions.get(symbol, 0.0)
            target_notional = current_pos
            in_cooldown = (self.bar_count - self.exit_bar.get(symbol, -10**9)) < COOLDOWN_BARS

            want_long = bull_votes >= MIN_VOTES and bear_votes < MIN_VOTES
            want_short = bear_votes >= MIN_VOTES and bull_votes < MIN_VOTES
            # BTC lead-lag: ETH/SOL longs blocked when BTC is sharply down, vice versa
            if symbol != "BTC":
                if want_long and btc_mom < -BTC_OPPOSE_THRESHOLD:
                    want_long = False
                if want_short and btc_mom > BTC_OPPOSE_THRESHOLD:
                    want_short = False
            # Flips (long<->short): allowed any time the signal flips.
            # Fresh entries from flat: blocked during cooldown.
            if want_long and (current_pos < 0 or (current_pos == 0 and not in_cooldown)):
                target_notional = equity * pos_pct
            elif want_short and (current_pos > 0 or (current_pos == 0 and not in_cooldown)):
                target_notional = -equity * pos_pct

            if current_pos != 0 and symbol in self.entry_prices:
                entry = self.entry_prices[symbol]
                if entry > 0:
                    pnl_pct = (bd.close - entry) / entry
                    if current_pos < 0:
                        pnl_pct = -pnl_pct
                    if pnl_pct < -atr_stop or pnl_pct > TAKE_PROFIT_PCT:
                        target_notional = 0.0
                    elif pnl_pct > PYRAMID_THRESHOLD:
                        # Add to winner if signal still aligned
                        if current_pos > 0 and want_long:
                            target_notional = current_pos * (1.0 + PYRAMID_SIZE)
                        elif current_pos < 0 and want_short:
                            target_notional = current_pos * (1.0 + PYRAMID_SIZE)

            if abs(target_notional - current_pos) > 1.0:
                signals.append(Signal(symbol=symbol, target_position=target_notional))
                if target_notional != 0 and current_pos == 0:
                    self.entry_prices[symbol] = bd.close
                elif target_notional == 0:
                    self.entry_prices.pop(symbol, None)
                    self.exit_bar[symbol] = self.bar_count

        return signals
