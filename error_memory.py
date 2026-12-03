import os, json, time, math
import numpy as np

MEMORY_FILE = "trades_memory.jsonl"

def record_trade_memory(coin: str, side: str, win: bool, pnl: float, features: dict):
    rec = {
        "ts": int(time.time()),
        "coin": coin,
        "side": side,
        "win": bool(win),
        "pnl": float(pnl),
        "features": {k: float(v) for k, v in features.items() if isinstance(v, (int, float, np.number))},
    }
    with open(MEMORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def compute_sample_weights(X_df, y_arr, half_life_days: float = 10.0) -> np.ndarray:
    w = np.ones(len(X_df), dtype=float)
    if not os.path.exists(MEMORY_FILE):
        return w
    now = time.time()
    lam = math.log(2.0) / max(half_life_days * 86400.0, 1.0)
    losses = []
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if not d.get("win", True):
                    age = max(now - d.get("ts", now), 0.0)
                    decay = math.exp(-lam * age)
                    if decay > 0.05:
                        losses.append((decay, d.get("features", {})))
    except Exception:
        return w
    if not losses:
        return w
    for decay, fdict in losses[-60:]:
        common = [k for k in fdict if k in X_df.columns][:12]
        if len(common) < 4:
            continue
        v = np.array([fdict[k] for k in common], dtype=float)
        m = X_df[common].values
        scale = np.std(m, axis=0) + 1e-9
        dist = np.mean(np.abs((m - v) / scale), axis=1)
        near = dist < 0.65
        w[near] = np.maximum(w[near], 1.0 + 1.0 * decay)
    return w
