import numpy as np
import pandas as pd
from scipy.signal import find_peaks

def detect_complex_and_ob(o_arr, h_arr, l_arr, c_arr, atr_arr):
    n = len(c_arr)
    hs, ihs, tl_up, tl_dn, mega = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    in_bull_ob, in_bear_ob = np.zeros(n), np.zeros(n)
    dist_bull_ob, dist_bear_ob = np.full(n, 5.0), np.full(n, 5.0)
    last_bull_ob, last_bear_ob = None, None

    for i in range(85, n):
        a = atr_arr[i]
        if np.isnan(a) or a <= 0:
            continue

        # ICT Order Blocks (свеча перед импульсом > 1.8 ATR)
        if c_arr[i-3] < o_arr[i-3] and (c_arr[i-1] - o_arr[i-2]) > a * 1.8:
            last_bull_ob = (l_arr[i-3], h_arr[i-3], i-3)
        if c_arr[i-3] > o_arr[i-3] and (o_arr[i-2] - c_arr[i-1]) > a * 1.8:
            last_bear_ob = (l_arr[i-3], h_arr[i-3], i-3)

        if last_bull_ob and (i - last_bull_ob[2]) <= 60:
            ob_l, ob_h, _ = last_bull_ob
            dist_bull_ob[i] = (c_arr[i] - ob_h) / a
            if l_arr[i] <= ob_h and c_arr[i] >= ob_l - a * 0.2:
                in_bull_ob[i] = 1.0
            if c_arr[i] < ob_l - a * 0.5:
                last_bull_ob = None

        if last_bear_ob and (i - last_bear_ob[2]) <= 60:
            ob_l, ob_h, _ = last_bear_ob
            dist_bear_ob[i] = (ob_l - c_arr[i]) / a
            if h_arr[i] >= ob_l and c_arr[i] <= ob_h + a * 0.2:
                in_bear_ob[i] = 1.0
            if c_arr[i] > ob_h + a * 0.5:
                last_bear_ob = None

        win_h, win_l = h_arr[i-80:i], l_arr[i-80:i]
        pks, _ = find_peaks(win_h, distance=6, prominence=a * 0.4)
        trs, _ = find_peaks(-win_l, distance=6, prominence=a * 0.4)

        if len(pks) >= 3:
            v1, v2, v3 = win_h[pks[-3]], win_h[pks[-2]], win_h[pks[-1]]
            if v2 > v1 + a * 0.3 and v2 > v3 + a * 0.3 and abs(v1 - v3) < a * 0.8 and (80 - pks[-1]) <= 10:
                hs[i] = 1.0
        if len(trs) >= 3:
            v1, v2, v3 = win_l[trs[-3]], win_l[trs[-2]], win_l[trs[-1]]
            if v2 < v1 - a * 0.3 and v2 < v3 - a * 0.3 and abs(v1 - v3) < a * 0.8 and (80 - trs[-1]) <= 10:
                ihs[i] = 1.0
        if len(pks) >= 2:
            x1, x2 = pks[-2], pks[-1]
            slope = (win_h[x2] - win_h[x1]) / (x2 - x1)
            tl_now = win_h[x2] + slope * (80 - x2)
            if slope < 0 and c_arr[i] > tl_now and c_arr[i-1] <= tl_now:
                tl_up[i] = 1.0
        if len(trs) >= 2:
            x1, x2 = trs[-2], trs[-1]
            slope = (win_l[x2] - win_l[x1]) / (x2 - x1)
            tl_now = win_l[x2] + slope * (80 - x2)
            if slope > 0 and c_arr[i] < tl_now and c_arr[i-1] >= tl_now:
                tl_dn[i] = 1.0
        if len(pks) >= 2 and len(trs) >= 2:
            if win_h[pks[-1]] > win_h[pks[-2]] and win_l[trs[-1]] < win_l[trs[-2]]:
                mega[i] = 1.0

    return hs, ihs, tl_up, tl_dn, mega, in_bull_ob, in_bear_ob, dist_bull_ob, dist_bear_ob
def extract_all_features(df, btc_df):
    c, o, h, l, v = df["c"], df["o"], df["h"], df["l"], df["v"]
    ema9, ema21, ema50, ema200 = c.ewm(span=9).mean(), c.ewm(span=21).mean(), c.ewm(span=50).mean(), c.ewm(span=200).mean()
    delta = c.diff()
    rsi = 100 - (100 / (1 + delta.clip(lower=0).rolling(14).mean() / ((-delta.clip(upper=0)).rolling(14).mean() + 1e-9)))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr, rng = tr.rolling(14).mean(), h - l + 1e-9

    ema50_slope = (ema50 - ema50.shift(12)) / (atr + 1e-9)
    low20, high20 = l.rolling(20).min(), h.rolling(20).max()
    pos20 = (c - low20) / (high20 - low20 + 1e-9)
    rsi_div = pos20 - (rsi / 100.0)
    vol_med = v / (v.rolling(30).median() + 1e-9)

    btc_c = btc_df["c"].reindex(df.index, method="ffill")
    ret1, ret3, ret6, ret12 = c.pct_change(1), c.pct_change(3), c.pct_change(6), c.pct_change(12)
    btc_ret1, btc_ret6 = btc_c.pct_change(1), btc_c.pct_change(6)
    alpha_6 = ret6 - btc_ret6
    btc_corr = ret1.rolling(24).corr(btc_ret1).fillna(0.5)
    btc_beta = (ret1.rolling(24).cov(btc_ret1) / (btc_ret1.rolling(24).var() + 1e-9)).clip(-3.0, 5.0).fillna(1.0)
    z_score_30 = (c - c.rolling(30).mean()) / (c.rolling(30).std() + 1e-9)

    o1, c1, h1, l1 = o.shift(1), c.shift(1), h.shift(1), l.shift(1)
    o2, c2, h2, l2 = o.shift(2), c.shift(2), h.shift(2), l.shift(2)
    rng1 = h1 - l1 + 1e-9

    bull_engulf = ((c1 < o1) & (c > o) & (c >= o1) & (o <= c1)).astype(float)
    bear_engulf = ((c1 > o1) & (c < o) & (c <= o1) & (o >= c1)).astype(float)
    small_mid = (c1 - o1).abs() < rng1 * 0.35
    morning_star = ((c2 < o2) & small_mid & (c > o) & (c > (o2 + c2) * 0.5)).astype(float)
    evening_star = ((c2 > o2) & small_mid & (c < o) & (c < (o2 + c2) * 0.5)).astype(float)
    inside_bar = ((h <= h1) & (l >= l1)).astype(float)
    double_top = (((h - h.shift(3).rolling(22).max()).abs() <= atr * 0.3) & (c < o)).astype(float)
    double_bottom = (((l - l.shift(3).rolling(22).min()).abs() <= atr * 0.3) & (c > o)).astype(float)

    three_soldiers = ((c > o) & (c1 > o1) & (c2 > o2) & (c > c1) & (c1 > c2) & ((c - o) > rng * 0.55) & ((c1 - o1) > rng1 * 0.55)).astype(float)
    three_crows = ((c < o) & (c1 < o1) & (c2 < o2) & (c < c1) & (c1 < c2) & ((o - c) > rng * 0.55) & ((o1 - c1) > rng1 * 0.55)).astype(float)
    tweezer_top = (((h - h1).abs() <= atr * 0.12) & (c1 > o1) & (c < o)).astype(float)
    tweezer_bottom = (((l - l1).abs() <= atr * 0.12) & (c1 < o1) & (c > o)).astype(float)
    railroad_bull = ((c1 < o1) & (c > o) & ((o1 - c1) > atr * 0.8) & ((c - o) > atr * 0.8) & ((c - o1).abs() < atr * 0.25)).astype(float)
    railroad_bear = ((c1 > o1) & (c < o) & ((c1 - o1) > atr * 0.8) & ((o - c) > atr * 0.8) & ((o1 - c).abs() < atr * 0.25)).astype(float)

    up_wick, lo_wick = (h - np.maximum(o, c)) / rng, (np.minimum(o, c) - l) / rng
    body_rel = (c - o).abs() / rng
    shooting_star = ((up_wick > 0.62) & (body_rel < 0.25) & (pos20 > 0.75)).astype(float)
    hammer_low = ((lo_wick > 0.62) & (body_rel < 0.25) & (pos20 < 0.25)).astype(float)
    wedge_squeeze = ((h.rolling(5).max() < h.shift(5).rolling(10).max()) & (l.rolling(5).min() > l.shift(5).rolling(10).min())).astype(float)
    breakout_up = ((c > h.shift(1).rolling(15).max()) & (vol_med > 1.4)).astype(float)
    breakout_dn = ((c < l.shift(1).rolling(15).min()) & (vol_med > 1.4)).astype(float)
    macd_hist = ((c.ewm(span=12).mean() - c.ewm(span=26).mean()) - (c.ewm(span=12).mean() - c.ewm(span=26).mean()).ewm(span=9).mean()) / (atr + 1e-9)
    macd_slope = macd_hist.diff(2)
    stoch_k = 100.0 * (c - l.rolling(14).min()) / (h.rolling(14).max() - l.rolling(14).min() + 1e-9)
    stoch_cross = (stoch_k - stoch_k.rolling(3).mean()) / 100.0

    tp = (h + l + c) / 3.0
    rmf = tp * v
    mfi_14 = 100.0 - (100.0 / (1.0 + pd.Series(np.where(tp > tp.shift(1), rmf, 0.0), index=df.index).rolling(14).sum() / (pd.Series(np.where(tp < tp.shift(1), rmf, 0.0), index=df.index).rolling(14).sum() + 1e-9)))
    obv_dir = np.sign(c.diff()).fillna(0) * v
    obv_slope = obv_dir.rolling(12).sum() / (v.rolling(12).sum() + 1e-9)

    is_f_hi = (h.shift(2) > h.shift(4)) & (h.shift(2) > h.shift(3)) & (h.shift(2) > h.shift(1)) & (h.shift(2) > h)
    is_f_lo = (l.shift(2) < l.shift(4)) & (l.shift(2) < l.shift(3)) & (l.shift(2) < l.shift(1)) & (l.shift(2) < l)
    frac_break_up = ((c > h.shift(2).where(is_f_hi).ffill()) & (c1 <= h.shift(2).where(is_f_hi).ffill())).astype(float)
    frac_break_dn = ((c < l.shift(2).where(is_f_lo).ffill()) & (c1 >= l.shift(2).where(is_f_lo).ffill())).astype(float)

    up_m, dn_m = h - h.shift(1), l.shift(1) - l
    plus_di = 100.0 * pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=df.index).rolling(14).sum() / (tr.rolling(14).sum() + 1e-9)
    minus_di = 100.0 * pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=df.index).rolling(14).sum() / (tr.rolling(14).sum() + 1e-9)
    adx_14 = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)).rolling(14).mean()
    di_diff = (plus_di - minus_di) / 100.0

    kc_range = 1.5 * tr.rolling(20).mean() + 1e-9
    ttm_squeeze = ((2.0 * c.rolling(20).std()) < kc_range).astype(float)
    kc_pos = (c - ema21) / kc_range
    cci_20 = ((tp - tp.rolling(20).mean()) / (0.015 * ((tp - tp.rolling(20).mean()).abs().rolling(20).mean() + 1e-9))).clip(-300, 300) / 100.0
    vol_roc_5 = v.rolling(5).mean() / (v.rolling(25).mean() + 1e-9)

    d_ema_1h, d_ema_4h = (c - c.ewm(span=600).mean()) / (atr + 1e-9), (c - c.ewm(span=2400).mean()) / (atr + 1e-9)
    delta_1h = c.diff(12)
    rsi_1h = 100 - (100 / (1 + delta_1h.clip(lower=0).rolling(168).mean() / ((-delta_1h.clip(upper=0)).rolling(168).mean() + 1e-9)))
    pos_4h = (c - l.rolling(288).min()) / (h.rolling(288).max() - l.rolling(288).min() + 1e-9)

    tenkan, kijun = (h.rolling(9).max() + l.rolling(9).min()) * 0.5, (h.rolling(26).max() + l.rolling(26).min()) * 0.5
    span_a, span_b = ((tenkan + kijun) * 0.5).shift(26), ((h.rolling(52).max() + l.rolling(52).min()) * 0.5).shift(26)
    cloud_top, cloud_bot = np.maximum(span_a, span_b), np.minimum(span_a, span_b)
    ichi_cloud_pos = np.where(c > cloud_top, (c - cloud_top) / (atr + 1e-9), np.where(c < cloud_bot, (c - cloud_bot) / (atr + 1e-9), 0.0))
    tenkan_kijun = (tenkan - kijun) / (atr + 1e-9)
    cmf_20 = (((c - l) - (h - c)) / rng * v).rolling(20).sum() / (v.rolling(20).sum() + 1e-9)

    poc_24h = (tp * (v ** 2)).rolling(288, min_periods=50).sum() / ((v ** 2).rolling(288, min_periods=50).sum() + 1e-9)
    dist_poc_24h = (c - poc_24h) / (atr + 1e-9)
    fib_ratio = (c - l.rolling(48).min()) / (h.rolling(48).max() - l.rolling(48).min() + 1e-9)
    fib_golden_pocket = ((fib_ratio >= 0.382) & (fib_ratio <= 0.618)).astype(float)
    vsa_stopping = ((vol_med > 2.2) & (body_rel < 0.35)).astype(float)
    vsa_no_demand = ((vol_med < 0.65) & (body_rel > 0.5)).astype(float)
    donchian_pos = (c - l.rolling(50).min()) / (h.rolling(50).max() - l.rolling(50).min() + 1e-9)

    hs, ihs, tl_up, tl_dn, mega, in_b_ob, in_s_ob, d_b_ob, d_s_ob = detect_complex_and_ob(o.values, h.values, l.values, c.values, atr.values)

    return pd.DataFrame({
        "ret1": ret1, "ret3": ret3, "ret6": ret6, "ret12": ret12,
        "d_ema9": (c - ema9) / c, "d_ema21": (c - ema21) / c, "d_ema50": (c - ema50) / c, "ema_cross": (ema9 - ema21) / c,
        "ema50_slope": ema50_slope, "rsi": rsi, "rsi_div": rsi_div, "atr_pct": atr / c,
        "body": (c - o) / rng, "up_wick": up_wick, "lo_wick": lo_wick, "vol_med": vol_med,
        "btc_ret1": btc_ret1, "btc_ret6": btc_ret6, "alpha_6": alpha_6,
        "btc_corr": btc_corr, "btc_beta": btc_beta, "z_score_30": z_score_30,
        "bull_engulf": bull_engulf, "bear_engulf": bear_engulf, "morning_star": morning_star, "evening_star": evening_star,
        "inside_bar": inside_bar, "double_top": double_top, "double_bottom": double_bottom,
        "three_soldiers": three_soldiers, "three_crows": three_crows, "tweezer_top": tweezer_top, "tweezer_bottom": tweezer_bottom,
        "railroad_bull": railroad_bull, "railroad_bear": railroad_bear, "shooting_star": shooting_star, "hammer_low": hammer_low,
        "wedge_squeeze": wedge_squeeze, "breakout_up": breakout_up, "breakout_dn": breakout_dn,
        "macd_hist": macd_hist, "macd_slope": macd_slope, "stoch_k": stoch_k, "stoch_cross": stoch_cross,
        "mfi_14": mfi_14, "obv_slope": obv_slope, "frac_break_up": frac_break_up, "frac_break_dn": frac_break_dn,
        "adx_14": adx_14, "di_diff": di_diff, "ttm_squeeze": ttm_squeeze, "kc_pos": kc_pos, "cci_20": cci_20, "vol_roc_5": vol_roc_5,
        "d_ema_1h": d_ema_1h, "d_ema_4h": d_ema_4h, "rsi_1h": rsi_1h, "pos_4h": pos_4h,
        "ichi_cloud_pos": ichi_cloud_pos, "tenkan_kijun": tenkan_kijun, "cmf_20": cmf_20,
        "dist_poc_24h": dist_poc_24h, "fib_ratio": fib_ratio, "fib_golden_pocket": fib_golden_pocket,
        "vsa_stopping": vsa_stopping, "vsa_no_demand": vsa_no_demand, "donchian_pos": donchian_pos,
        "head_shoulders": hs, "inv_head_shoulders": ihs, "tl_break_up": tl_up, "tl_break_dn": tl_dn, "megaphone": mega,
        "in_bull_ob": in_b_ob, "in_bear_ob": in_s_ob, "dist_bull_ob": d_b_ob, "dist_bear_ob": d_s_ob,
        "trend_up": (ema50 > ema200).astype(int)
    }, index=df.index).reset_index(drop=True)
