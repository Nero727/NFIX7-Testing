import math
import time
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd
from freqtrade.plugins.pairlist.IPairList import IPairList


class VolatilityStructureFilter(IPairList):
    """
    Custom pairlist filter that removes pairs with hostile volatility structure:
    jump-dominated, tail-heavy, regime-flippy, or dead-then-spike signatures.
    """

    def __init__(self, exchange, pairlistmanager, config: Dict[str, Any], pairlistconfig: Dict[str, Any], botstate):
        super().__init__(exchange, pairlistmanager, config, pairlistconfig, botstate)
        self.timeframe = pairlistconfig.get("timeframe", config.get("timeframe", "5m"))
        self.window = pairlistconfig.get("window_candles", 576)  # default: ~2 days of 5m
        self.cache_ttl = pairlistconfig.get("cache_ttl", 1800)  # seconds
        self.jump_top_k = pairlistconfig.get("jump_top_k", 5)
        self.jump_share_max = pairlistconfig.get("jump_share_max", 0.3)
        self.kurtosis_max = pairlistconfig.get("kurtosis_max", 15.0)
        self.vol_ratio_max = pairlistconfig.get("vol_ratio_max", 4.0)
        self.flat_sigma = pairlistconfig.get("flat_sigma", 0.5)
        self.spike_sigma = pairlistconfig.get("spike_sigma", 4.0)
        self.flat_prob_min = pairlistconfig.get("flat_prob_min", 0.75)
        self.spike_prob_min = pairlistconfig.get("spike_prob_min", 0.01)

        self._cache: Dict[str, Tuple[float, bool]] = {}

    def short_desc(self) -> str:
        return "VolatilityStructureFilter"

    def verify_blacklist(self, pair: str) -> bool:
        return True  # do not alter blacklist behaviour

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
            f"VolatilityStructureFilter: kept {len(result)}/{len(pairlist)} "
            f"(removed {filtered_count})"
        )
        return result

    def _is_ok(self, pair: str) -> bool:
        try:
            df = self.dp.get_pair_dataframe(pair, self.timeframe)
        except Exception as e:
            self._log.debug(f"{pair} dropped: error fetching df ({e})")
            return False

        if df is None or len(df) < self.window + 5:
            self._log.debug(f"{pair} dropped: not enough candles")
            return False

        closes = df["close"].tail(self.window + 1)
        if closes.isnull().any():
            self._log.debug(f"{pair} dropped: NaN in closes")
            return False

        rets = np.log(closes).diff().dropna()
        if len(rets) < self.window:
            self._log.debug(f"{pair} dropped: not enough returns")
            return False

        abs_rets = np.abs(rets)
        if abs_rets.sum() == 0:
            self._log.debug(f"{pair} dropped: zero returns")
            return False
        topk = abs_rets.nlargest(self.jump_top_k).sum()
        jump_share = topk / abs_rets.sum()
        if jump_share > self.jump_share_max:
            self._log.debug(f"{pair} dropped: jump_share {jump_share:.3f} > {self.jump_share_max}")
            return False

        kurt = float(pd.Series(rets).kurt())
        if math.isfinite(kurt) and kurt > self.kurtosis_max:
            self._log.debug(f"{pair} dropped: kurtosis {kurt:.1f} > {self.kurtosis_max}")
            return False

        half = len(rets) // 2
        older = rets.iloc[:half]
        recent = rets.iloc[half:]
        older_vol = older.std()
        recent_vol = recent.std()
        if older_vol > 0 and recent_vol / older_vol > self.vol_ratio_max:
            self._log.debug(f"{pair} dropped: vol_ratio {recent_vol/older_vol:.2f} > {self.vol_ratio_max}")
            return False

        sigma = rets.std()
        if sigma > 0:
            flat_prob = (abs_rets < self.flat_sigma * sigma).mean()
            spike_prob = (abs_rets > self.spike_sigma * sigma).mean()
            if flat_prob > self.flat_prob_min and spike_prob > self.spike_prob_min:
                self._log.debug(
                    f"{pair} dropped: dead-then-spike flat_prob {flat_prob:.2f} spike_prob {spike_prob:.3f}"
                )
                return False

        return True
