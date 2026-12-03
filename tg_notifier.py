import io
import requests
import pandas as pd
import mplfinance as mpf


class TelegramChartNotifier:
    def __init__(self, bot_token: str = "", chat_id: str = "", proxy_url: str | None = None):
        self.bot_token = bot_token.strip()
        self.chat_id = str(chat_id).strip()
        self.session = requests.Session()
        if proxy_url:
            self.session.proxies = {"http": proxy_url, "https": proxy_url}

    @property
    def enabled(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    def render_setup_chart(self, df_5m: pd.DataFrame, coin: str, side: str, entry: float, sl: float, tp: float, prob: float) -> bytes:
        plot_df = df_5m.tail(65).copy()
        if not isinstance(plot_df.index, pd.DatetimeIndex):
            if "t" in plot_df.columns:
                plot_df.index = pd.to_datetime(plot_df["t"], unit="ms", utc=True).tz_convert("Europe/Moscow")
            else:
                plot_df.index = pd.date_range(end=pd.Timestamp.now(tz="Europe/Moscow"), periods=len(plot_df), freq="5min")

        rename_map = {"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"}
        plot_df = plot_df.rename(columns={k: v for k, v in rename_map.items() if k in plot_df.columns})

        mc = mpf.make_marketcolors(up="#26a69a", down="#ef5350", edge="inherit", wick="inherit", volume="in")
        style = mpf.make_mpf_style(base_mpf_style="nightclouds", marketcolors=mc, facecolor="#0d1117", figcolor="#0d1117", gridcolor="#1f2937", gridstyle="--")
        hlines = dict(hlines=[tp, entry, sl], colors=["#00e676", "#38bdf8", "#ff5252"], linestyle=["-", "--", "-"], linewidths=[1.8, 1.4, 1.8])

        buf = io.BytesIO()
        mpf.plot(
            plot_df[["Open", "High", "Low", "Close", "Volume"]],
            type="candle", style=style, volume=True, hlines=hlines, mav=(9, 21),
            title=f"J.A.R.V.I.S. V0 | {coin}-USD {side} ({prob:.1f}%)",
            figsize=(10, 5.5), savefig=dict(fname=buf, dpi=130, bbox_inches="tight", facecolor="#0d1117"),
        )
        buf.seek(0)
        return buf.read()

    def send_text(self, text: str):
        if not self.enabled: return
        try:
            self.session.post(f'https://telegram.org{self.bot_token}/sendMessage', data={'chat_id': self.chat_id, 'text': text, 'parse_mode': 'HTML'}, timeout=10)
        except Exception as e:
            self.send_text(f'VHOD {coin} {side} @ {entry} | TP {tp} | SL {sl} | {prob:.1f}%')
            print('[TG TEXT ERR]', e)

    def send_text(self,text):
        if self.enabled:
            try: self.session.post('https://api.telegram.org/bot'+self.bot_token+chr(47)+'sendMessage',data={'chat_id':self.chat_id,'text':text,'parse_mode':'HTML'},timeout=10)
            except Exception as e:
            self.send_text(f'VHOD {coin} {side} @ {entry} | TP {tp} | SL {sl} | {prob:.1f}%') print(e)
    def send_signal_with_chart(self, df_5m, coin, side, entry, sl, tp, prob, risk_usd, notional_usd, orderflow_note=""):
        img_bytes = self.render_setup_chart(df_5m, coin, side, entry, sl, tp, prob)
        with open("last_signal.png", "wb") as f:
            f.write(img_bytes)

        if not self.enabled:
            print("[TG] Скриншот сохранён локально в D:\\jarvis\\last_signal.png")
            return

        icon = "🟢 ЛОНГ" if side == "LONG" else "🔴 ШОРТ"
        caption = (
            f"⚡ <b>J.A.R.V.I.S. V0 | {icon} {coin}-USD</b>\n"
            f"🎯 Уверенность: <b>{prob:.1f}%</b>\n\n"
            f"📍 Вход (Market 1m): <code>{entry:.4f}</code>\n"
            f"🛑 Стоп (-2.5%): <code>{sl:.4f}</code>\n"
            f"✅ Тейк (+4.5%): <code>{tp:.4f}</code>\n\n"
            f"💰 Риск: <b>${risk_usd:.2f}</b> | Объём: <b>${notional_usd:.1f}</b>\n"
            f"🛡 Hyperliquid: <i>{orderflow_note}</i>"
        )
        url = f"https://telegram.org{self.bot_token}/sendPhoto"
        try:
            r = self.session.post(url, data={"chat_id": self.chat_id, "caption": caption, "parse_mode": "HTML"}, files={"photo": ("setup.png", img_bytes, "image/png")}, timeout=10)
            r.raise_for_status()
        except Exception as e:
            self.send_text(f'VHOD {coin} {side} @ {entry} | TP {tp} | SL {sl} | {prob:.1f}%')
            self.send_text(f'⚡ <b>ВХОД {coin} {side}</b>\nЦена: <code>${entry:.4f}</code>\nSL: <code>${sl:.4f}</code> / TP: <code>${tp:.4f}</code>\nВероятность: <b>{prob:.1f}%</b> / Риск: <b>${risk_usd:.2f}</b> (Объём: ${notional_usd:.1f})')
            
            print(f"[TG Warning] {e}")
