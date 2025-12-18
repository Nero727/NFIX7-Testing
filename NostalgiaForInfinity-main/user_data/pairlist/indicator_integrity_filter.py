import time
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd
from freqtrade.plugins.pairlist.IPairList import IPairList


def _compute_rsi(series: pd.Series, length: int) -> pd.Series:
    """Lightweight RSI implementation without ta-lib dependency."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(length, min_periods=length).mean()
    avg_loss = loss.rolling(length, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


class IndicatorIntegrityFilter(IPairList):
    """
    Lightweight sanity filter to drop pairs with bad microstructure for indicators:
    too many flat candles, saturated RSI, or unstable sign flips.
    """

    def __init__(self, exchange, pairlistmanager, config: Dict[str, Any], pairlistconfig: Dict[str, Any], botstate):
        super().__init__(exchange, pairlistmanager, config, pairlistconfig, botstate)
        self.timeframe = pairlistconfig.get("timeframe", config.get("timeframe", "5m"))
        self.window = pairlistconfig.get("window_candles", 200)
        self.cache_ttl = pairlistconfig.get("cache_ttl", 1800)
        self.flat_epsilon = pairlistconfig.get("flat_epsilon", 0.0005)
        self.flat_pct_max = pairlistconfig.get("flat_pct_max", 0.3)
        self.rsi_length = pairlistconfig.get("rsi_length", 14)
        self.rsi_sat_pct_max = pairlistconfig.get("rsi_sat_pct_max", 0.4)
        self.deadzone = pairlistconfig.get("deadzone", 0.0)
        self.dir_disagree_pct_max = pairlistconfig.get("dir_disagree_pct_max", 0.55)

        self._cache: Dict[str, Tuple[float, bool]] = {}

    def short_desc(self) -> str:
        return "IndicatorIntegrityFilter"

    def verify_blacklist(self, pair: str) -> bool:
        return True

    def filter_pairlist(self, pairlist: List[str], tickers: Dict[str, Any]) -> List[str]:
        now = time.time()
        result: List[str] = []
        for pair in pairlist:
            cached = self._cache.get(pair)
            if cached and now - cached[0] < self.cache_ttl:
                if cached[1]:
                    result.append(pair)
                continue

            ok = self._is_ok(pair)
            self._cache[pair] = (now, ok)
            if ok:
                result.append(pair)
        filtered_count = len(pairlist) - len(result)
        self._log.debug(
            f"IndicatorIntegrityFilter: kept {len(result)}/{len(pairlist)} (removed {filtered_count})"
        )
        return result

    def _is_ok(self, pair: str) -> bool:
        try:
            df = self.dp.get_pair_dataframe(pair, self.timeframe)
        except Exception as e:
            self._log.debug(f"{pair} dropped: error fetching df ({e})")
            return False

        if df is None or len(df) < self.window + self.rsi_length + 5:
            self._log.debug(f"{pair} dropped: not enough candles")
            return False

        closes = df["close"].tail(self.window + self.rsi_length + 5)
        if closes.isnull().any():
            self._log.debug(f"{pair} dropped: NaN in closes")
            return False

        rets = closes.pct_change().dropna()
        if len(rets) < self.window:
            self._log.debug(f"{pair} dropped: not enough returns")
            return False

        # Flat candle test
        eps = self.flat_epsilon
        pct_flat = (np.abs(rets) < eps).mean()
        if pct_flat > self.flat_pct_max:
            self._log.debug(f"{pair} dropped: pct_flat {pct_flat:.2f} > {self.flat_pct_max}")
            return False

        # RSI saturation test
        rsi = _compute_rsi(closes, self.rsi_length).dropna()
        if len(rsi) < self.window:
            self._log.debug(f"{pair} dropped: not enough RSI samples")
            return False
        sat = ((rsi > 70) | (rsi < 30)).mean()
        if sat > self.rsi_sat_pct_max:
            self._log.debug(f"{pair} dropped: RSI sat pct {sat:.2f} > {self.rsi_sat_pct_max}")
            return False

        # Sign-disagreement (RSI change vs fwd return)
        rsi_chg = rsi.diff().dropna()
        fwd_ret = closes.pct_change().shift(-1).dropna()
        n = min(len(rsi_chg), len(fwd_ret))
        if n < self.window:
            self._log.debug(f"{pair} dropped: not enough samples for sign-disagree test")
            return False
        rsi_chg_clip = rsi_chg.iloc[:n].copy()
        rsi_chg_clip[np.abs(rsi_chg_clip) < self.deadzone] = 0.0
        prod = (rsi_chg_clip * fwd_ret.iloc[:n])
        disagree_pct = (np.sign(prod) < 0).mean()
        if disagree_pct > self.dir_disagree_pct_max:
            self._log.debug(
                f"{pair} dropped: dir_disagree_pct {disagree_pct:.2f} > {self.dir_disagree_pct_max}"
            )
            return False

        return True
