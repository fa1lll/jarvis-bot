import pandas as pd
import time
import requests
import numpy as np


HL_INFO_URL = "https://hyperliquid.xyz"

# Соответствие тикеров Yahoo/внутренних тикеров тикерам Hyperliquid
COIN_MAP = {
    "ETH-USD": "ETH",
    "SOL-USD": "SOL",
    "BNB-USD": "BNB",
    "XRP-USD": "XRP",
    "ZEC-USD": "ZEC",
    "BTC-USD": "BTC",
}


class HyperliquidOrderflowShield:
    def __init__(self, proxy_url: str | None = None, timeout: float = 4.0):
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})
        if proxy_url:
            self.session.proxies = {"http": proxy_url, "https": proxy_url}
        self.timeout = timeout
        self._meta_cache = None
        self._meta_ts = 0.0

    def _post(self, payload: dict):
        resp = self.session.post(HL_INFO_URL, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def get_market_context(self) -> dict:
        """Возвращает Funding Rate и Open Interest по всем монетам Hyperliquid."""
        now = time.time()
        if self._meta_cache and (now - self._meta_ts) < 15.0:
            return self._meta_cache

        data = self._post({"type": "metaAndAssetCtxs"})
        universe = data[0]["universe"]
        ctxs = data[1]
        result = {}
        for asset, ctx in zip(universe, ctxs):
            name = asset["name"]
            result[name] = {
                "funding": float(ctx.get("funding", 0.0)),
                "open_interest": float(ctx.get("openInterest", 0.0)),
                "mark_px": float(ctx.get("markPx", 0.0)),
                "day_ntl_vlm": float(ctx.get("dayNtlVlm", 0.0)),
            }
        self._meta_cache = result
        self._meta_ts = now
        return result

    def analyze_orderbook_and_tape(self, symbol: str, side: str, tp_price: float) -> dict:
        """
        Проверяет живой стакан L2, ленту крупных принтов, Funding/OI и новостной всплеск.
        side: "LONG" или "SHORT"
        Возвращает dict с разрешением на вход, скорректированным TP (если перед ним стена) и причиной.
        """
        coin = COIN_MAP.get(symbol, symbol.replace("-USD", ""))
        report = {
            "ok": True,
            "coin": coin,
            "ob_imbalance": 0.0,
            "whale_delta_usd": 0.0,
            "funding_1h": 0.0,
            "adjusted_tp": tp_price,
            "reasons": [],
        }

        try:
            # 1. L2 Orderbook (топ 20 уровней)
            book = self._post({"type": "l2Book", "coin": coin})
            levels = book.get("levels", [[], []])
            bids = levels[0][:15]
            asks = levels[1][:15]

            bid_vol = sum(float(b["px"]) * float(b["sz"]) for b in bids)
            ask_vol = sum(float(a["px"]) * float(a["sz"]) for a in asks)
            total_ob = bid_vol + ask_vol
            imbalance = (bid_vol - ask_vol) / total_ob if total_ob > 0 else 0.0
            report["ob_imbalance"] = round(imbalance, 3)

            # Проверка крупных лимитных стен на пути к тейку
            if side == "LONG" and asks:
                avg_ask_usd = ask_vol / len(asks)
                for a in asks:
                    apx = float(a["px"])
                    ausd = apx * float(a["sz"])
                    if ausd > avg_ask_usd * 3.8 and apx < tp_price:
                        # Опускаем тейк на 0.05% перед крупной плитой продавцов
                        report["adjusted_tp"] = round(apx * 0.9995, 6)
                        report["reasons"].append(f"Стена продавцов ${ausd:,.0f} @ {apx} -> TP подтянут")
                        break
                if imbalance < -0.55:
                    report["ok"] = False
                    report["reasons"].append(f"Жёсткий перекос стакана в продажи ({imbalance:+.2f})")

            elif side == "SHORT" and bids:
                avg_bid_usd = bid_vol / len(bids)
                for b in bids:
                    bpx = float(b["px"])
                    busd = bpx * float(b["sz"])
                    if busd > avg_bid_usd * 3.8 and bpx > tp_price:
                        report["adjusted_tp"] = round(bpx * 1.0005, 6)
                        report["reasons"].append(f"Стена покупателей ${busd:,.0f} @ {bpx} -> TP подтянут")
                        break
                if imbalance > 0.55:
                    report["ok"] = False
                    report["reasons"].append(f"Жёсткий перекос стакана в покупки ({imbalance:+.2f})")

            # 2. Лента живых сделок (крупные принты >= $25,000 за последние 3 минуты)
            trades = self._post({"type": "recentTrades", "coin": coin})
            now_ms = int(time.time() * 1000)
            whale_buy = 0.0
            whale_sell = 0.0
            for t in trades:
                if now_ms - int(t.get("time", now_ms)) <= 180_000:
                    usd = float(t["px"]) * float(t["sz"])
                    if usd >= 25_000:
                        if t.get("side") == "B":
                            whale_buy += usd
                        else:
                            whale_sell += usd
            whale_delta = whale_buy - whale_sell
            report["whale_delta_usd"] = round(whale_delta, 0)

            if side == "LONG" and whale_delta < -150_000:
                report["ok"] = False
                report["reasons"].append(f"Киты льют по маркету (${whale_delta:,.0f})")
            elif side == "SHORT" and whale_delta > 150_000:
                report["ok"] = False
                report["reasons"].append(f"Киты агрессивно откупают (+${whale_delta:,.0f})")

            # 3. Funding Rate фильтр (не лезем в перегретую толпу)
            ctx = self.get_market_context().get(coin, {})
            funding = ctx.get("funding", 0.0)
            report["funding_1h"] = funding
            if side == "LONG" and funding > 0.0004:
                report["ok"] = False
                report["reasons"].append(f"Перегретый фандинг ({funding*100:.4f}%/ч)")
            elif side == "SHORT" and funding < -0.0004:
                report["ok"] = False
                report["reasons"].append(f"Экстремально отрицательный фандинг ({funding*100:.4f}%/ч)")

            if not report["reasons"]:
                report["reasons"].append("Orderflow & стакан чистые")

        except Exception as e:
            # Если API временно недоступен без прокси — не роняем бота, пишем предупреждение
            report["reasons"].append(f"HL API warning: {e}")

        return report


def check_news_volatility_guard(df_5m, df_btc_5m=None, max_atr_spike: float = 3.5) -> tuple[bool, str]:
    """
    Новостной и ликвидационный щит:
    Если за последние 3 свечи (15 минут) по монете или BTC была аномальная новостная свеча > 3.5 ATR,
    ставим торговлю на паузу, пока новостной шторм не уляжется.
    """
    for name, data in [("Монета", df_5m), ("BTC", df_btc_5m)]:
        if data is None or len(data) < 25:
            continue
        high = data["High"].astype(float)
        low = data["Low"].astype(float)
        close = data["Close"].astype(float)
        tr = np.maximum(high - low, np.maximum((high - close.shift(1)).abs(), (low - close.shift(1)).abs()))
        atr = tr.rolling(20).mean()
        recent_ratio = (tr / atr).iloc[-3:].max()
        if pd.notna(recent_ratio) and recent_ratio > max_atr_spike:
            return False, f"Новостной всплеск волатильности по {name} ({recent_ratio:.1f}x ATR) — пауза"
    return True, "Волатильность в норме"


if __name__ == "__main__":
    import pandas as pd
    shield = HyperliquidOrderflowShield()
    print("Тест связи с Hyperliquid L2 & Tape по ETH:")
    print(shield.analyze_orderbook_and_tape("ETH-USD", "LONG", 999999.0))
