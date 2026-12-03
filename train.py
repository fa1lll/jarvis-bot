import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier

from market_feed import fetch_candles_fast
from features_lab import extract_all_features
from quant_physics import extract_quant_physics
from smc_engine import add_smc_features
from pro_alpha_lab import extract_pro_alpha
from quant_regime_lab import extract_quant_regime
from error_memory import compute_sample_weights

COINS = ["ETH", "SOL", "BNB", "XRP", "ZEC", "AVAX", "LINK"]
MOVE_THR = 0.0025

def build_v0_features(df, btc_df):
    X_base = extract_all_features(df, btc_df).reset_index(drop=True)
    X_quant = extract_quant_physics(df).reset_index(drop=True)
    X_pro = extract_pro_alpha(df, btc_df).reset_index(drop=True)
    X_reg = extract_quant_regime(df, btc_df).reset_index(drop=True)
    df_cap = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
    df_smc = add_smc_features(df_cap)
    smc_cols = [c for c in df_smc.columns if c.startswith("smc_")]
    X_smc = df_smc[smc_cols].reset_index(drop=True)
    X = pd.concat([X_base, X_quant, X_pro, X_reg, X_smc], axis=1)
    return X.loc[:, ~X.columns.duplicated()]

def train_v0_brain():
    print("[J.A.R.V.I.S. V0+] Obuchenie ansamblya LGB+CB+ET + Meta-Labeling (220+ faktorov)...", flush=True)
    btc_df = fetch_candles_fast("BTC", 60, "5m")
    raw_dfs = {coin: fetch_candles_fast(coin, 60, "5m") for coin in COINS}
    min_raw = min([len(btc_df)] + [len(d) for d in raw_dfs.values()])
    btc_df = btc_df.iloc[-min_raw:].reset_index(drop=True)
    for coin in COINS:
        raw_dfs[coin] = raw_dfs[coin].iloc[-min_raw:].reset_index(drop=True)

    full_X, full_y = [], []
    for coin in COINS:
        X = build_v0_features(raw_dfs[coin], btc_df)
        df = raw_dfs[coin]
        up_move = (df["h"].rolling(6).max().shift(-6) - df["c"]) / df["c"]
        dn_move = (df["c"] - df["l"].rolling(6).min().shift(-6)) / df["c"]
        y = np.where((up_move > MOVE_THR) & (up_move > dn_move * 1.35), 1,
                      np.where((dn_move > MOVE_THR) & (dn_move > up_move * 1.35), 2, 0))
        mask = (~X.isna().any(axis=1)) & (np.arange(len(df)) < len(df) - 6)
        full_X.append(X[mask].drop(columns=["trend_up"], errors="ignore"))
        full_y.append(y[mask])

    X_all = pd.concat(full_X, ignore_index=True)
    y_all = np.concatenate(full_y)
    swel = compute_sample_weights(X_all, y_all)

    scout = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, max_depth=4, num_leaves=15, min_child_samples=80, class_weight="balanced", random_state=42, verbose=-1)
    scout.fit(X_all, y_all, sample_weight=swel)
    sel_cols = pd.Series(scout.feature_importances_, index=X_all.columns).sort_values(ascending=False).head(45).index.tolist()

    m_lgb = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, num_leaves=15, min_child_samples=80, subsample=0.8, colsample_bytree=0.8, class_weight="balanced", random_state=42, verbose=-1)
    m_cb = CatBoostClassifier(iterations=400, learning_rate=0.04, depth=5, auto_class_weights="Balanced", random_seed=42, verbose=0)
    m_et = ExtraTreesClassifier(n_estimators=250, max_depth=10, min_samples_leaf=40, class_weight="balanced", n_jobs=-1, random_state=42)
    m_lgb.fit(X_all[sel_cols], y_all, sample_weight=swel)
    m_cb.fit(X_all[sel_cols], y_all, sample_weight=swel)
    m_et.fit(X_all[sel_cols], y_all, sample_weight=swel)

    p1 = 0.45 * m_lgb.predict_proba(X_all[sel_cols]) + 0.35 * m_cb.predict_proba(X_all[sel_cols]) + 0.20 * m_et.predict_proba(X_all[sel_cols])
    pred_cls = np.argmax(p1, axis=1)
    act_mask = pred_cls > 0
    meta_y = (pred_cls[act_mask] == y_all[act_mask]).astype(int)
    m_meta = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, max_depth=3, num_leaves=8, min_child_samples=50, random_state=42, verbose=-1)
    if len(np.unique(meta_y)) > 1:
        m_meta.fit(X_all[sel_cols][act_mask], meta_y)
    else:
        m_meta = None

    payload = {"lgb": m_lgb, "cb": m_cb, "et": m_et, "meta": m_meta, "cols": sel_cols, "trained_at": pd.Timestamp.now(tz="UTC").isoformat()}
    joblib.dump(payload, "jarvis_brain_v0.pkl")
    print(f"[J.A.R.V.I.S. V0+] Mozg sohranen! Top-10 faktorov: {sel_cols[:10]}", flush=True)
    return payload

if __name__ == "__main__":
    train_v0_brain()
