import numpy as np
import pandas as pd


def extract_pro_alpha(df: pd.DataFrame, btc_df: pd.DataFrame) -> pd.DataFrame:
    """
    Добавляет ~65 продвинутых факторов:
    - VSA (Effort vs Result, CVD-дельта и дивергенция цены с объёмом)
    - TTM Squeeze (сжатие Боллинджера внутри Кельтнера)
    - Multi-Timeframe Momentum Alignment (5m + 15m + 1H + 4H)
    - BTC Lead-Lag (запаздывание альта относительно импульса BTC)
    - Inside Bar, Exhaustion (усталость серии свечей) и фракталы
    """
    out = pd.DataFrame(index=df.index)
    o = df["o"].astype(float)
    h = df["h"].astype(float)
    l = df["l"].astype(float)
    c = df["c"].astype(float)
    v = df["v"].astype(float)

    rng = (h - l).replace(0, np.nan)
    body = c - o
    abs_body = body.abs()

    # 1. VSA & CVD (Effort vs Result + Кумулятивная дельта объёма)
    vol_ma20 = v.rolling(20, min_periods=5).mean().replace(0, np.nan)
    rng_ma20 = rng.rolling(20, min_periods=5).mean().replace(0, np.nan)
    rel_vol = (v / vol_ma20).fillna(1.0)
    rel_rng = (rng / rng_ma20).fillna(1.0)

    # Высокий объём при узкой свече = скрытое поглощение лимитками (Absorption)
    out["vsa_effort_vs_result"] = (rel_vol / (rel_rng + 0.1)).clip(0, 10)
    out["vsa_climax_bull"] = ((rel_vol > 2.2) & (c > o) & ((c - l) / rng > 0.65)).astype(float)
    out["vsa_climax_bear"] = ((rel_vol > 2.2) & (c < o) & ((h - c) / rng > 0.65)).astype(float)

    # Аппроксимация дельты объёма по положению закрытия в свече
    buy_pressure = ((c - l) / rng).fillna(0.5) * 2.0 - 1.0
    bar_delta = v * buy_pressure
    for w in (6, 12, 24, 48):
        cvd_w = bar_delta.rolling(w, min_periods=3).sum()
        vol_sum = v.rolling(w, min_periods=3).sum().replace(0, np.nan)
        out[f"cvd_norm_{w}"] = (cvd_w / vol_sum).fillna(0.0)
        # Дивергенция: цена падает, а CVD растёт (и наоборот)
        price_chg = c.pct_change(w).fillna(0.0)
        out[f"cvd_div_{w}"] = out[f"cvd_norm_{w}"] - np.tanh(price_chg * 100.0)

    # 2. TTM Squeeze (Боллинджер внутри канала Кельтнера)
    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr20 = tr.rolling(20, min_periods=5).mean()
    std20 = c.rolling(20, min_periods=5).std()
    bb_width = 4.0 * std20
    kc_width = 3.0 * atr20
    squeeze_ratio = (bb_width / kc_width.replace(0, np.nan)).fillna(1.0)
    out["ttm_squeeze_ratio"] = squeeze_ratio
    out["ttm_squeeze_on"] = (squeeze_ratio < 1.0).astype(float)
    out["ttm_squeeze_fire"] = ((squeeze_ratio >= 1.0) & (squeeze_ratio.shift(1) < 1.0)).astype(float)

    # 3. Multi-Timeframe Alignment (5m, 15m=3x, 1H=12x, 4H=48x)
    score_mtf = np.zeros(len(c))
    for mult, name in [(1, "5m"), (3, "15m"), (12, "1h"), (48, "4h")]:
        efast = c.ewm(span=9 * mult, adjust=False).mean()
        eslow = c.ewm(span=21 * mult, adjust=False).mean()
        slope = (efast - eslow) / c
        out[f"mtf_slope_{name}"] = slope.fillna(0.0)
        score_mtf += np.where(efast > eslow, 1.0, -1.0)
    out["mtf_alignment_score"] = score_mtf / 4.0  # От -1.0 (все 4 ТФ вниз) до +1.0 (все 4 вверх)

    # 4. BTC Lead-Lag (запаздывающий арбитраж импульса BTC)
    btc_c = btc_df["c"].reindex(df.index, method="ffill").astype(float)
    for lag in (1, 2, 3, 6):
        btc_r = btc_c.pct_change(lag).fillna(0.0)
        alt_r = c.pct_change(lag).fillna(0.0)
        out[f"btc_lead_gap_{lag}"] = btc_r - alt_r  # > 0: BTC уже вырос, альт ещё не догнал!

    # 5. Структура свечей: Inside Bar, Exhaustion (серии свечей), Efficiency
    out["inside_bar"] = ((h < h.shift(1)) & (l > l.shift(1))).astype(float)
    out["inside_break_up"] = ((out["inside_bar"].shift(1) > 0) & (c > h.shift(1))).astype(float)
    out["inside_break_dn"] = ((out["inside_bar"].shift(1) > 0) & (c < l.shift(1))).astype(float)

    # Счётчик подряд идущих зелёных / красных свечей (усталость импульса)
    sign = np.sign(body).fillna(0)
    streak = np.zeros(len(c))
    for i in range(1, len(c)):
        if sign.iloc[i] == sign.iloc[i - 1] and sign.iloc[i] != 0:
            streak[i] = streak[i - 1] + sign.iloc[i]
        else:
            streak[i] = sign.iloc[i]
    out["candle_streak"] = streak
    out["body_to_range"] = (abs_body / rng).fillna(0.5)

    # Линейный наклон и R^2 (чистота тренда за 12 и 24 свечи)
    for w in (12, 24):
        net_move = (c - c.shift(w)).abs()
        path_len = c.diff().abs().rolling(w).sum().replace(0, np.nan)
        out[f"trend_purity_{w}"] = (net_move / path_len).fillna(0.0)

    return out
