import io,os,threading,time,requests,pandas as pd,mplfinance as mpf
class TelegramChartNotifier:
    def __init__(self,bot_token="",chat_id="",proxy_url=None):
        self.bot_token=(bot_token or os.environ.get("TG_TOKEN","")).strip()
        self.chat_id=str(chat_id or os.environ.get("TG_CHAT_ID","")).strip()
        self.session=requests.Session()
        if proxy_url: self.session.proxies={"http":proxy_url,"https":proxy_url}
        self._st=None; self._pr=None; self._u=0
    @property
    def enabled(self): return bool(self.bot_token and self.chat_id)
    def bind_live(self,s,p):
        self._st,self._pr=s,p
        if self.enabled: threading.Thread(target=self._poll,daemon=True).start()
    def _mids(self):
        try: return {k:float(v) for k,v in self.session.post("https://api.hyperliquid.xyz/info",json={"type":"allMids"},timeout=5).json().items()}
        except Exception: return {}
    def send_text(self,text):
        if not self.enabled: return
        try: self.session.post(f"https://api.telegram.org/bot{self.bot_token}/sendMessage",data={"chat_id":self.chat_id,"text":text,"parse_mode":"HTML"},timeout=10)
        except Exception as e: print("[TG ERR]",e,flush=True)
    def send_signal_with_chart(self,df_5m,coin,side,entry,sl,tp,prob,risk_usd,notional_usd,reason=""):
        if not self.enabled: return
        cap=f"⚡ {L}b{G}ВХОД: {coin}-USD ({side}){L}/b{G}\n💵 Вход: {L}code{G}${entry:.4f}{L}/code{G}\n🎯 TP: {L}code{G}${tp:.4f}{L}/code{G} / 🛑 SL: {L}code{G}${sl:.4f}{L}/code{G}\n🧠 ИИ: {L}b{G}{prob:.1f}%{L}/b{G} / Риск: {L}b{G}${risk_usd:.2f}{L}/b{G} (Vol: ${notional_usd:.1f})"
        try:
            d=df_5m.tail(45).copy(); d.index=pd.to_datetime(d["t"],unit="ms"); d=d.rename(columns={"o":"Open","h":"High","l":"Low","c":"Close","v":"Volume"})
            buf=io.BytesIO(); mpf.plot(d,type="candle",style="charles",hlines=dict(hlines=[entry,tp,sl],colors=["#38bdf8","#22c55e","#ef4444"],linestyle="--"),savefig=dict(fname=buf,dpi=120,bbox_inches="tight")); buf.seek(0)
            r=self.session.post(f"https://api.telegram.org/bot{self.bot_token}/sendPhoto",data={"chat_id":self.chat_id,"caption":cap,"parse_mode":"HTML"},files={"photo":(f"{coin}.png",buf,"image/png")},timeout=15)
            if r.status_code!=200: self.send_text(cap)
        except Exception as e:
            print("[TG CHART FALLBACK]",e,flush=True); self.send_text(cap)
    def send_close_report(self,coin,side,is_tp,en,ex,sl,tp,pnl,bal):
        ic="✅ TAKE PROFIT" if is_tp else "❌ STOP LOSS"
        self.send_text(f"{ic} - {L}b{G}{coin}-USD ({side}){L}/b{G}\n📊 Вход: {L}code{G}${en:.4f}{L}/code{G} - {L}code{G}${ex:.4f}{L}/code{G}\n🎯 TP: {L}code{G}${tp:.4f}{L}/code{G} / 🛑 SL: {L}code{G}${sl:.4f}{L}/code{G}\n💸 Итог: {L}b{G}{pnl:+.2f}${L}/b{G} / 💰 Баланс: {L}b{G}${bal:.2f}{L}/b{G}")
    def _poll(self):
        while True:
            try:
                r=self.session.get(f"https://api.telegram.org/bot{self.bot_token}/getUpdates",params={"offset":self._u+1,"timeout":20},timeout=25).json()
                for x in r.get("result",[]):
                    self._u=x["update_id"]; m=x.get("message",{})
                    if str(m.get("chat",{}).get("id",""))!=self.chat_id: continue
                    t=(m.get("text") or "").strip().lower()
                    if t in ("/prob","/probs","/start"):
                        mids=self._mids(); pr=self._pr or {}
                        ls=["📊 ЖИВЫЕ ВЕРОЯТНОСТИ (TOP-30):"]
                        for k in ["ETH","SOL","BNB","XRP","ZEC"]:
                            v=pr.get(k,{}); px=v.get("px",mids.get(k,0))
                            ls.append(f"• {k} (${px:.4f}): L {v.get('l',0):.1f}% / S {v.get('s',0):.1f}% / Meta {v.get('m',0):.2f}")
                        self.send_text("\n".join(ls))
                    elif t=="/status":
                        st=self._st or {}; ps=st.get("positions",{}); mids=self._mids(); tot_u=0.0
                        ls=[f"💰 Баланс: ${st.get('bal',0):.2f} (Активно: {len(ps)}/3)"]
                        for k,p in ps.items():
                            en=float(p["entry"]); cur=mids.get(k,en); sd=p["side"]; ru=float(p.get("risk_usd",p.get("ru",1.42))); sld=max(abs(en-float(p["sl"])),1e-9); vol=float(p.get("notional_usd",ru/(sld/en)))
                            diff=(cur-en)/en if sd=="LONG" else (en-cur)/en
                            upnl=ru*((cur-en if sd=="LONG" else en-cur)/sld); tot_u+=upnl
                            ls.append(f"• {k} {sd}: En ${en:.4f} - ${cur:.4f} ({upnl:+.2f}$ / {diff*100:+.2f}%) / Vol: ${vol:.1f} (Risk: ${ru:.2f}) / TP ${p['tp']:.4f} / SL ${p['sl']:.4f}")
                        if ps: ls.append(f"📈 Плавающий PnL: {tot_u:+.2f}$ (Эквити: ${st.get('bal',0)+tot_u:.2f})")
                        else: ls.append("Открытых сделок сейчас нет.")
                        self.send_text("\n".join(ls))
            except Exception: time.sleep(5)
