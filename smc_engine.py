import numpy as np
import pandas as pd


def add_smc_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Добавляет боевые признаки Smart Money Concept (SMC) без заглядывания в будущее:
    1. Liquidity Sweep / SFP (сбор стопов за локальными экстремумами с возвратом тела)
    2. FVG (Fair Value Gap / Имбаланс) и тест 50% зоны (Consequent Encroachment)
    3. BOS / CHoCH (слом локальной рыночной структуры)
    4. Asia Session High / Low (снятие пулов азиатской ликвидности)
    5. Premium / Discount Equilibrium (положение цены относительно 50% диапазона)
    """
    out = df.copy()
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    open_ = out["Open"].astype(float)
    close = out["Close"].astype(float)

    body_top = np.maximum(open_, close)
    body_bot = np.minimum(open_, close)
    candle_range = (high - low).replace(0, np.nan)

    # 1. Liquidity Sweep / SFP (сбор ликвидности за 15 и 30 свечей)
    for win in (15, 30):
        prev_high = high.shift(1).rolling(win, min_periods=win).max()
        prev_low = low.shift(1).rolling(win, min_periods=win).min()

        # Медвежий свип (сняли верхние стопы, но закрылись телом ниже предыдущего хая)
        bear_sweep = ((high > prev_high) & (body_top < prev_high)).astype(float)
        # Бычий свип (сняли нижние стопы, но закрылись телом выше предыдущего лоя)
        bull_sweep = ((low < prev_low) & (body_bot > prev_low)).astype(float)

        out[f"smc_bull_sweep_{win}"] = bull_sweep
        out[f"smc_bear_sweep_{win}"] = bear_sweep
        # Память о недавнем свипе (за последние 3 свечи)
        out[f"smc_bull_sweep_recent_{win}"] = bull_sweep.rolling(3, min_periods=1).max()
        out[f"smc_bear_sweep_recent_{win}"] = bear_sweep.rolling(3, min_periods=1).max()

    # 2. Fair Value Gap (FVG) и тест зоны 50% (Consequent Encroachment)
    # Бычий FVG формируется на свече i-1, когда Low[i] > High[i-2]
    bull_fvg_gap = low - high.shift(2)
    is_bull_fvg = (bull_fvg_gap > 0).astype(float)
    bull_fvg_mid = (low + high.shift(2)) / 2.0

    # Медвежий FVG формируется, когда High[i] < Low[i-2]
    bear_fvg_gap = low.shift(2) - high
    is_bear_fvg = (bear_fvg_gap > 0).astype(float)
    bear_fvg_mid = (low.shift(2) + high) / 2.0

    # Отслеживаем последний актуальный FVG (до 12 свечей назад)
    last_bull_mid = bull_fvg_mid.where(is_bull_fvg > 0).ffill(limit=12)
    last_bear_mid = bear_fvg_mid.where(is_bear_fvg > 0).ffill(limit=12)

    out["smc_bull_fvg_active"] = last_bull_mid.notna().astype(float)
    out["smc_bear_fvg_active"] = last_bear_mid.notna().astype(float)

    # Расстояние от текущей цены до 50% FVG (нормализованное на диапазон свечи)
    out["smc_dist_bull_fvg50"] = ((close - last_bull_mid) / close).fillna(0.0)
    out["smc_dist_bear_fvg50"] = ((last_bear_mid - close) / close).fillna(0.0)

    # Флаг ретеста 50% FVG (тень зашла в зону 50%, а закрытие удержалось)
    out["smc_bull_fvg50_retest"] = (
        last_bull_mid.notna() & (low <= last_bull_mid) & (close >= last_bull_mid)
    ).astype(float)
    out["smc_bear_fvg50_retest"] = (
        last_bear_mid.notna() & (high >= last_bear_mid) & (close <= last_bear_mid)
    ).astype(float)

    # 3. BOS / CHoCH (Слом локальной структуры)
    swing_high_8 = high.shift(1).rolling(8, min_periods=8).max()
    swing_low_8 = low.shift(1).rolling(8, min_periods=8).min()

    bos_up = (close > swing_high_8).astype(float)
    bos_down = (close < swing_low_8).astype(float)
    out["smc_bos_up"] = bos_up
    out["smc_bos_down"] = bos_down

    # CHoCH: слом вверх сразу после недавнего медвежьего давления / свипа снизу
    out["smc_choch_bull"] = (
        (bos_up > 0) & (out["smc_bull_sweep_recent_15"].shift(1).fillna(0) > 0)
    ).astype(float)
    out["smc_choch_bear"] = (
        (bos_down > 0) & (out["smc_bear_sweep_recent_15"].shift(1).fillna(0) > 0)
    ).astype(float)

    # 4. Asia Session Liquidity (00:00 - 07:00 UTC)
    if isinstance(out.index, pd.DatetimeIndex):
        hours_utc = out.index.tz_convert("UTC").hour if out.index.tz is not None else out.index.hour
        dates_utc = out.index.tz_convert("UTC").date if out.index.tz is not None else out.index.date

        asia_mask = (hours_utc >= 0) & (hours_utc < 7)
        asia_high = high.where(asia_mask).groupby(dates_utc).transform("max").ffill()
        asia_low = low.where(asia_mask).groupby(dates_utc).transform("min").ffill()

        # Не заглядываем в будущее внутри самой азиатской сессии
        asia_high = asia_high.where(~asia_mask, np.nan).ffill()
        asia_low = asia_low.where(~asia_mask, np.nan).ffill()

        out["smc_asia_high_sweep"] = ((high > asia_high) & (close < asia_high)).fillna(False).astype(float)
        out["smc_asia_low_sweep"] = ((low < asia_low) & (close > asia_low)).fillna(False).astype(float)
        out["smc_dist_asia_high"] = ((asia_high - close) / close).fillna(0.0)
        out["smc_dist_asia_low"] = ((close - asia_low) / close).fillna(0.0)
    else:
        out["smc_asia_high_sweep"] = 0.0
        out["smc_asia_low_sweep"] = 0.0
        out["smc_dist_asia_high"] = 0.0
        out["smc_dist_asia_low"] = 0.0

    # 5. Premium / Discount Equilibrium (0 = дно диапазона 48 свечей, 1 = хай, 0.5 = баланс)
    eq_high = high.rolling(48, min_periods=12).max()
    eq_low = low.rolling(48, min_periods=12).min()
    eq_span = (eq_high - eq_low).replace(0, np.nan)
    out["smc_premium_discount"] = ((close - eq_low) / eq_span).fillna(0.5).clip(0.0, 1.0)

    # Сила откупа / продаж по теням (Wick Rejection)
    upper_wick = high - body_top
    lower_wick = body_bot - low
    out["smc_bull_wick_ratio"] = (lower_wick / candle_range).fillna(0.0)
    out["smc_bear_wick_ratio"] = (upper_wick / candle_range).fillna(0.0)

    return out
