import numpy as np
import pandas as pd

def compute_hurst_series(close_arr, window=50):
    n = len(close_arr)
    hurst = np.full(n, 0.5)
    lags = np.array([2, 4, 8, 16])
    log_lags = np.log(lags)

    for i in range(window, n, 10):
        ts = close_arr[i - window:i]
        if np.any(ts <= 0):
            continue
        log_ts = np.log(ts)
        tau = [np.std(log_ts[lag:] - log_ts[:-lag]) for lag in lags]
        if min(tau) > 1e-9:
            poly = np.polyfit(log_lags, np.log(tau), 1)
            hurst[i] = np.clip(float(next(poly.flat)), 0.1, 0.95)
    return hurst

def extract_quant_physics(df):
    c, h, l, v = df["c"], df["h"], df["l"], df["v"]
    ret1 = c.pct_change(1).fillna(0)

    # 1. Показатель Хёрста (>0.55 тренд, <0.45 возврат к среднему/флэт)
    hurst_50 = compute_hurst_series(c.values, window=50)

    # 2. Асимметрия (Skewness) и Эксцесс (Kurtosis — толстые хвосты/сквизы) за 24 свечи (2 часа)
    ret_skew_24 = ret1.rolling(24).skew().fillna(0).clip(-4, 4)
    ret_kurt_24 = ret1.rolling(24).kurt().fillna(0).clip(-3, 15)

    # 3. Суточный VWAP Z-Score (отклонение от VWAP в сигмах)
    tp = (h + l + c) / 3.0
    vwap = (tp * v).rolling(288, min_periods=30).sum() / (v.rolling(288, min_periods=30).sum() + 1e-9)
    vwap_std = (tp - vwap).rolling(60).std() + 1e-9
    vwap_z = ((c - vwap) / vwap_std).clip(-4, 4)

    # 4. Энтропия знаков свечей за 20 баров (1.0 = полный хаос 50/50, <0.7 = направленный поток)
    up_prob = (ret1 > 0).astype(float).rolling(20).mean().clip(0.01, 0.99)
    shannon_ent = -(up_prob * np.log2(up_prob) + (1 - up_prob) * np.log2(1 - up_prob))

    return pd.DataFrame({
        "hurst_50": hurst_50,
        "ret_skew_24": ret_skew_24.values,
        "ret_kurt_24": ret_kurt_24.values,
        "vwap_z": vwap_z.values,
        "shannon_ent": shannon_ent.values
    }, index=df.index).reset_index(drop=True)
import numpy as np
import pandas as pd
import yfinance as yf
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesClassifier
from features_lab import extract_all_features
from quant_physics import extract_quant_physics

COINS = ["ETH", "SOL", "BNB", "XRP", "ZEC"]

def fetch(coin, period="60d", interval="5m"):
    df = yf.Ticker(f"{coin}-USD").history(period=period, interval=interval)
    df = df.rename(columns={"Open": "o", "High": "h", "Low": "l", "Close": "c", "Volume": "v"})
    return df[["o", "h", "l", "c", "v"]].dropna()

