import numpy as np
import pandas as pd


def extract_quant_regime(df: pd.DataFrame, btc_df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    o = df["o"].astype(float)
    h = df["h"].astype(float)
    l = df["l"].astype(float)
    c = df["c"].astype(float)
    v = df["v"].astype(float)

    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr14 = tr.rolling(14, min_periods=5).mean().replace(0, np.nan)

    # 1. Equal Highs / Equal Lows (EQH / EQL — пулы стопов Smart Money)
    for w in (20, 40):
        roll_h = h.shift(1).rolling(w, min_periods=5).max()
        roll_l = l.shift(1).rolling(w, min_periods=5).min()
        out[f"eqh_magnet_{w}"] = ((roll_h - h).abs() < 0.25 * atr14).astype(float)
        out[f"eql_magnet_{w}"] = ((l - roll_l).abs() < 0.25 * atr14).astype(float)
        out[f"dist_eqh_{w}"] = ((roll_h - c) / atr14).fillna(0.0).clip(-5, 5)
        out[f"dist_eql_{w}"] = ((c - roll_l) / atr14).fillna(0.0).clip(-5, 5)

    # 2. Garman-Klass волатильность (скрытое давление внутри свечи)
    log_hl = np.log((h / l.replace(0, np.nan)).clip(lower=1e-9))
    log_co = np.log((c / o.replace(0, np.nan)).clip(lower=1e-9))
    gk_var = 0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)
    out["gk_vol_14"] = np.sqrt(gk_var.rolling(14, min_periods=5).mean().clip(lower=0)).fillna(0.0)
    out["gk_vol_ratio"] = (out["gk_vol_14"] / out["gk_vol_14"].rolling(48, min_periods=10).mean().replace(0, np.nan)).fillna(1.0)

    # 3. Скорость и ускорение цены (1-я и 2-я производные)
    ema8 = c.ewm(span=8, adjust=False).mean()
    vel = ema8.diff(2) / atr14
    out["price_velocity"] = vel.fillna(0.0).clip(-5, 5)
    out["price_accel"] = vel.diff(2).fillna(0.0).clip(-5, 5)

    # 4. Dynamic BTC Decoupling (отвязка от BTC и переток объёма)
    btc_c = btc_df["c"].reindex(df.index, method="ffill").astype(float)
    btc_v = btc_df["v"].reindex(df.index, method="ffill").astype(float)
    alt_r1 = c.pct_change(1).fillna(0.0)
    btc_r1 = btc_c.pct_change(1).fillna(0.0)

    corr12 = alt_r1.rolling(12, min_periods=6).corr(btc_r1).fillna(0.5)
    corr48 = alt_r1.rolling(48, min_periods=12).corr(btc_r1).fillna(0.5)
    out["btc_corr_12"] = corr12
    out["btc_corr_drop"] = corr12 - corr48

    alt_rel_v = v / v.rolling(24, min_periods=5).mean().replace(0, np.nan)
    btc_rel_v = btc_v / btc_v.rolling(24, min_periods=5).mean().replace(0, np.nan)
    out["vol_flow_vs_btc"] = (alt_rel_v / (btc_rel_v + 0.1)).fillna(1.0).clip(0, 10)

    # 5. Психологические круглые уровни и относительная активность часа
    step = np.maximum(c * 0.01, 1e-6)
    out["dist_round_level"] = ((c - np.round(c / step) * step) / atr14).fillna(0.0).clip(-3, 3)

    v_same_h = (v.shift(288).fillna(v) + v.shift(576).fillna(v) + v.shift(864).fillna(v)) / 3.0
    out["tod_rel_volume"] = (v / v_same_h.replace(0, np.nan)).fillna(1.0).clip(0, 10)
    return out
