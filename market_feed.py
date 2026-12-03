import os, time
requests = None
import pandas as pd
import yfinance as yf

CACHE_DIR = "data_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def fetch_candles_fast(coin: str, days: int = 60, interval: str = "5m", use_cache: bool = True) -> pd.DataFrame:
    cache_path = os.path.join(CACHE_DIR, f"{coin}_{interval}_{days}d.pkl")
    if use_cache and os.path.exists(cache_path):
        if time.time() - os.path.getmtime(cache_path) < 3600 * 24:
            return pd.read_pickle(cache_path)
    df = yf.download(f"{coin}-USD", period=f"{days}d", interval=interval, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={"Open": "o", "High": "h", "Low": "l", "Close": "c", "Volume": "v"})
    df["t"] = [int(ts.timestamp() * 1000) for ts in df.index]
    df = df[["t", "o", "h", "l", "c", "v"]].dropna().drop_duplicates("t").sort_values("t").reset_index(drop=True)
    if use_cache and days >= 15 and len(df) > 100:
        df.to_pickle(cache_path)
    return df
