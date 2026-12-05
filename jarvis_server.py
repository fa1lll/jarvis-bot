import os,threading,time
threading.Thread(target=lambda:(time.sleep(20800),os._exit(0)),daemon=True).start()
import os,json,time,threading,joblib
import numpy as np,pandas as pd,yfinance as yf,lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from train import build_v0_features
from hl_orderflow import HyperliquidOrderflowShield,check_news_volatility_guard
from tg_notifier import TelegramChartNotifier

COINS=["BNB","SOL","XRP","AVAX"]
STATE_FILE,MODEL_FILE="state_v0.json","jarvis_brain_v0_gold.pkl"
RISK_PCT,MAX_POS,HL_FEE=0.045,3,0.00045
TG_BOT_TOKEN=os.environ.get("TG_TOKEN","")
TG_CHAT_ID=os.environ.get("TG_CHAT_ID","")
PROXY_URL=os.getenv("JARVIS_PROXY","")

def load_state():
 if os.path.exists(STATE_FILE):
  try:
   with open(STATE_FILE,"r",encoding="utf-8") as f:
    d=json.load(f);d.setdefault("cache",{});d.setdefault("positions",{})
    if d.get("pos") and not d["positions"]:d["positions"][d["pos"]["coin"]]=d["pos"]
    d.setdefault("peak",d.get("bal",39.71));return d
  except Exception as e:print("[ERR]",e,flush=True)
 return{"coin":"ETH","bal":39.71,"peak":39.71,"pos":None,"positions":{},"history":[],"cache":{}}

def save_state(st):
 clean={k:v for k,v in st.items() if k!="cache"}
 with open(STATE_FILE,"w",encoding="utf-8") as f:json.dump(clean,f,ensure_ascii=False,indent=2)

def fetch_candles(coin,period="15d",interval="5m"):
 try:
  import urllib.request as _ur,json as _js
  days=int(str(period).replace("d","")) if "d" in str(period) else 15
  step=60000 if interval=="1m" else 300000
  end_ms=int(time.time()*1000);start_ms=end_ms-days*86400000
  url="".join(["ht","tps://api.","hyperliquid.xyz/info"])
  rows=[];cur=start_ms
  while cur<end_ms:
   chunk_end=min(end_ms,cur+4800*step)
   body=_js.dumps({"type":"candleSnapshot","req":{"coin":coin,"interval":interval,"startTime":cur,"endTime":chunk_end}}).encode()
   res=_js.loads(_ur.urlopen(_ur.Request(url,data=body,headers={"Content-Type":"application/json"}),timeout=12).read().decode())
   if not res:break
   rows.extend(res);cur=int(res[-1]["t"])+step
   if len(res)<100:break
  if rows:
   df=pd.DataFrame(rows).drop_duplicates("t")
   for col in ["o","h","l","c","v"]:df[col]=df[col].astype(float)
   df["t"]=df["t"].astype(int)
   return df[["t","o","h","l","c","v"]].dropna().sort_values("t").reset_index(drop=True)
 except Exception:
  pass
 df=yf.Ticker(f"{coin}-USD").history(period=period,interval=interval)
 df=df.rename(columns={"Open":"o","High":"h","Low":"l","Close":"c","Volume":"v"})
 df["t"]=[int(ts.timestamp()*1000) for ts in df.index]
 return df[["t","o","h","l","c","v"]].dropna().drop_duplicates("t").sort_values("t").reset_index(drop=True)


def train_gold_brain(win=None):
 if win:send(win,{"log":f"[{time.strftime('%H:%M:%S')}] Obuchenie V0+ GOLD..."})
 btc=fetch_candles("BTC","60d","5m")
 Xs,ys,cols=[],[],None
 for c in COINS:
  d=fetch_candles(c,"60d","5m");m=min(len(btc),len(d))
  d,b=d.iloc[-m:].reset_index(drop=True),btc.iloc[-m:].reset_index(drop=True)
  X=build_v0_features(d,b)
  up=(d["h"].rolling(6).max().shift(-6)-d["c"])/d["c"]
  dn=(d["c"]-d["l"].rolling(6).min().shift(-6))/d["c"]
  y=np.where(up.gt(0.0025)&up.gt(dn*1.35),1,np.where(dn.gt(0.0022)&dn.gt(up*1.35),2,0))
  v=np.arange(len(d)-10)
  if cols is None:cols=list(X.columns)
  Xs.append(X.iloc[v][cols]);ys.append(y[v])
 Xa,ya=pd.concat(Xs,ignore_index=True),np.concatenate(ys)
 _rk=lgb.LGBMClassifier(n_estimators=220,learning_rate=0.04,num_leaves=31,random_state=42,verbose=-1).fit(Xa,ya)
 cols=[c for _,c in sorted(zip(_rk.feature_importances_,cols),reverse=True)][:30]
 Xa=Xa[cols]
 m1=lgb.LGBMClassifier(n_estimators=220,learning_rate=0.04,num_leaves=31,random_state=42,verbose=-1).fit(Xa,ya)
 m2=CatBoostClassifier(iterations=260,learning_rate=0.05,depth=6,random_seed=42,thread_count=-1,verbose=0).fit(Xa,ya)
 m3=ExtraTreesClassifier(n_estimators=180,max_depth=12,random_state=42,n_jobs=-1).fit(Xa.fillna(0),ya)
 pt=0.45*m1.predict_proba(Xa)+0.35*m2.predict_proba(Xa)+0.20*m3.predict_proba(Xa.fillna(0))
 ym=(np.where(pt[:,1]>pt[:,2],1,2)==ya).astype(int)
 mm=lgb.LGBMClassifier(n_estimators=120,learning_rate=0.04,num_leaves=15,random_state=42,verbose=-1).fit(Xa,ym)
 pl={"lgb":m1,"cat":m2,"et":m3,"meta":mm,"cols":cols,"trained_at":pd.Timestamp.now(tz="UTC").isoformat()}
 joblib.dump(pl,MODEL_FILE)
 if win:send(win,{"log":f"[{time.strftime('%H:%M:%S')}] V0+ GOLD obuchen!"})
 return pl

def load_or_train_brain():
 if os.path.exists(MODEL_FILE):
  try:
   pl=joblib.load(MODEL_FILE)
   if(pd.Timestamp.now(tz="UTC")-pd.Timestamp(pl.get("trained_at","2020-01-01T00:00:00Z")))<pd.Timedelta(hours=24):return pl
  except Exception as e:print("[ERR]",e,flush=True)
 return train_gold_brain()

STATE=load_state()
BRAIN=joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None
HL_SHIELD=HyperliquidOrderflowShield(proxy_url=PROXY_URL or None)
LIVE_PROBS={}
LIVE_PROBS={}
TG_BOT=TelegramChartNotifier(bot_token=TG_BOT_TOKEN,chat_id=TG_CHAT_ID,proxy_url=PROXY_URL or None)
def check_1m_sniper_trigger(coin,side):
 try:
  df1m=fetch_candles(coin,"1d","1m").rename(columns={"o":"Open","h":"High","l":"Low","c":"Close"}).tail(8)
  if len(df1m)<5:return True,0.0,"1m fallback"
  o,h,l,c=df1m["Open"].values,df1m["High"].values,df1m["Low"].values,df1m["Close"].values
  px=float(c[-1])
  if side=="LONG":
   if min(l[-4:-1])<max(h[-6:-2]) and (c[-1]>o[-1]) and (c[-1]>h[-2] or c[-1]>(h[-2]+l[-2])/2.0):return True,px,"1m Snaiper: otkat + razvorot vverh"
   return False,px,"1m ozhidanie otkata v long"
  else:
   if max(h[-4:-1])>min(l[-6:-2]) and (c[-1]<o[-1]) and (c[-1]<l[-2] or c[-1]<(h[-2]+l[-2])/2.0):return True,px,"1m Snaiper: otskok + slom vniz"
   return False,px,"1m ozhidanie otskoka v short"
 except Exception:return True,0.0,"1m skip"

def send(win,data):
 try:win.evaluate_js(f"updateUI({json.dumps(data,ensure_ascii=False)})")
 except Exception as e:print("[ERR]",e,flush=True)

def push_coin(win,coin):
 d=STATE["cache"].get(coin)
 if not d:return
 send(win,{"coin":coin,"price":d["price"],"trend":d["trend"],"pLong":d["pLong"],"pShort":d["pShort"],"pats":d["pats"]})
 try:
  sig=STATE["positions"].get(coin)
  win.evaluate_js(f"drawTV({json.dumps(d['tv'])},{json.dumps(sig)})")
 except Exception as e:print("[ERR]",e,flush=True)

class API:
 def set_coin(self,coin):
  if coin in COINS:STATE["coin"]=coin;push_coin(win,coin)

def scan_loop(win):
 global BRAIN;time.sleep(1.2)
 if BRAIN is None:BRAIN=train_gold_brain(win)
 send(win,{"bal":STATE["bal"],"log":f"[{time.strftime('%H:%M:%S')}] J.A.R.V.I.S. V0+ GOLD zapushen - Risk 4.5% - Do {MAX_POS} poz."})
 try:
  import urllib.request as ur,urllib.parse as up
  u_tg="".join(["ht","tps://tg-jarvis.","bordenis926.workers.dev/bot"])+TG_BOT_TOKEN+"/sendMessage?chat_id="+TG_CHAT_ID+"&text="+up.quote(f"🤖 J.A.R.V.I.S. V0+ GOLD подключён!\n💰 Демо-баланс: ${STATE['bal']:.2f} (Риск 4.5%, до {MAX_POS} поз.)")
  ur.urlopen(ur.Request(u_tg,headers={"User-Agent":"Mozilla/5.0"}),timeout=8)
 except Exception as e:print("[TG]",e,flush=True)
 try:
  import urllib.request as ur,urllib.parse as up
  u_tg="".join(["ht","tps://tg-jarvis.","bordenis926.workers.dev/bot"])+TG_BOT_TOKEN+"/sendMessage?chat_id="+TG_CHAT_ID+"&text="+up.quote(f"🤖 J.A.R.V.I.S. V0+ GOLD подключён!\n💰 Демо-баланс: ${STATE['bal']:.2f} (Риск 4.5%, до {MAX_POS} поз.)")
  ur.urlopen(ur.Request(u_tg,headers={"User-Agent":"Mozilla/5.0"}),timeout=8)
 except Exception as e:print("[TG]",e,flush=True)
 while True:
  try:
   if(pd.Timestamp.now(tz="UTC")-pd.Timestamp(BRAIN.get("trained_at","2020-01-01T00:00:00Z")))>=pd.Timedelta(hours=24):BRAIN=train_gold_brain(win)
  except Exception as e:print("[ERR]",e,flush=True)
  try:btc_df=fetch_candles("BTC","15d","5m")
  except Exception:time.sleep(5);continue
  cands=[]
  for coin in COINS:
   try:
    df5=fetch_candles(coin,"15d","5m")
    if len(df5)<620:continue
    m=min(len(btc_df),len(df5));df5_m=df5.iloc[-m:].reset_index(drop=True);btc_m=btc_df.iloc[-m:].reset_index(drop=True)
    Xa=build_v0_features(df5_m,btc_m);rl=Xa.iloc[[-1]]
    tu=int(rl["trend_up"].values.item())==1;rsi=float(rl["rsi_1h"].values.item())
    tt="🟢 Voshodyashiy (1H/4H)" if tu else "🔴 Nishodyashiy (1H/4H)"
    Xin=rl[BRAIN["cols"]]
    pr=0.45*BRAIN["lgb"].predict_proba(Xin)+0.35*BRAIN["cat"].predict_proba(Xin)+0.20*BRAIN["et"].predict_proba(Xin.fillna(0))
    mp=float(BRAIN["meta"].predict_proba(Xin).ravel().item(1));pl,ps=float(pr.ravel().item(1)*100),float(pr.ravel().item(2)*100)
    px=float(df5_m["c"].iloc[-1]);LIVE_PROBS[coin]={"px":px,"l":pl,"s":ps,"m":mp};op=float(df5_m["o"].iloc[-1]);atr=float((df5_m["h"]-df5_m["l"]).rolling(14).mean().iloc[-1])
    pats=[]
    if rl.get("smc_bull_sweep_recent_15",pd.Series()).values.item()>0:pats.append("SMC Sweep Bull")
    if rl.get("smc_bear_sweep_recent_15",pd.Series()).values.item()>0:pats.append("SMC Sweep Bear")
    if rl.get("smc_bull_fvg50_retest",pd.Series()).values.item()>0 or rl.get("smc_bear_fvg50_retest",pd.Series()).values.item()>0:pats.append("Retest 50% FVG")
    if rl.get("smc_choch_bull",pd.Series()).values.item()>0 or rl.get("smc_choch_bear",pd.Series()).values.item()>0:pats.append("CHoCH")
    if rl.get("in_bull_ob",pd.Series()).values.item()>0 or rl.get("in_bear_ob",pd.Series()).values.item()>0:pats.append("ICT Order Block")
    tv=[{"time":int(r["t"]//1000)+10800,"open":float(r["o"]),"high":float(r["h"]),"low":float(r["l"]),"close":float(r["c"])} for _,r in df5_m.tail(85).iterrows()]
    STATE["cache"][coin]={"price":px,"trend":tt,"pLong":pl,"pShort":ps,"pats":", ".join(pats) or "Skanirovanie SMC...","tv":tv}
    if coin==STATE["coin"]:push_coin(win,coin)
    pos=STATE["positions"].get(coin)
    if pos:
     htp=(pos["side"]=="LONG" and px>=pos["tp"]) or (pos["side"]=="SHORT" and px<=pos["tp"])
     hsl=(pos["side"]=="LONG" and px<=pos["sl"]) or (pos["side"]=="SHORT" and px>=pos["sl"])
     if htp or hsl:
      ru=pos["risk_u"];rru=1.85 if pos["side"]=="LONG" else 2.1;fu=round(pos["notional_u"]*HL_FEE,3)
      pnl=round((ru*rru-fu) if htp else (-ru-fu),2);STATE["bal"]=round(STATE["bal"]+pnl,2);STATE["peak"]=max(STATE["peak"],STATE["bal"])
      STATE["history"].append({"time":time.strftime("%Y-%m-%d %H:%M"),"coin":coin,"side":pos["side"],"pnl":pnl,"bal":STATE["bal"]})
      rt=f"✅ TAKE +${pnl:.2f} ({coin})" if htp else f"❌ STOP -${abs(pnl):.2f} ({coin})"
      del STATE["positions"][coin];STATE["pos"]=next(iter(STATE["positions"].values()),None);save_state(STATE)
      send(win,{"bal":STATE["bal"],"sigTitle":f"POZICIY: {len(STATE['positions'])}/{MAX_POS}","sigInfo":"Ozhidanie setapa...","log":f"[{time.strftime('%H:%M:%S')}] {rt} - Bal: ${STATE['bal']:.2f}","jLog":f"[{time.strftime('%H:%M:%S')}] {rt} - ${STATE['bal']:.2f}","sound":1})
      try:
       import urllib.request as ur,urllib.parse as up
       u_tg="".join(["ht","tps://tg-jarvis.","bordenis926.workers.dev/bot"])+TG_BOT_TOKEN+"/sendMessage?chat_id="+TG_CHAT_ID+"&text="+up.quote(f"{rt}\n💰 Новый баланс: ${STATE['bal']:.2f}")
       ur.urlopen(ur.Request(u_tg,headers={"User-Agent":"Mozilla/5.0"}),timeout=8)
      except Exception:pass
     continue
    if mp<0.45 or abs(px-op)>1.45*atr:continue
    amed=float((df5_m["h"]-df5_m["l"]).rolling(14).mean().rolling(288,min_periods=20).median().iloc[-1]); bm=float(btc_m["c"].iloc[-1])>float(btc_m["c"].rolling(2016,min_periods=1).mean().iloc[-1])
    if atr<0.78*amed:continue
    if tu and pl>=(52.5 if bm else 62.0) and rsi<65.0:cands.append((pl,coin,"LONG",px,atr,df5_m))
    elif (not tu) and ps>=(51.8 if not bm else 62.0) and rsi>30.0:cands.append((ps,coin,"SHORT",px,atr,df5_m))
   except Exception as e:print("[ERR]",e,flush=True)
  for pv,coin,cs,px,atr,df5_m in sorted(cands,reverse=True)[:max(0,MAX_POS-len(STATE["positions"]))]:
   try:
    dcap=df5_m.rename(columns={"o":"Open","h":"High","l":"Low","c":"Close","v":"Volume"})
    bcap=btc_df.rename(columns={"o":"Open","h":"High","l":"Low","c":"Close","v":"Volume"})
    vg,gm=check_news_volatility_guard(dcap,bcap)
    if not vg:send(win,{"log":f"[{time.strftime('%H:%M:%S')}] 🛡 {coin}: {gm}"});continue
    sok,p1m,sm=check_1m_sniper_trigger(coin,cs)
    if not sok:send(win,{"log":f"[{time.strftime('%H:%M:%S')}] 🎯 {coin} ({pv:.1f}%): {sm}"});continue
    en=p1m if p1m>0 else px;sld=max(atr*1.45,en*0.0045);rru=1.85 if cs=="LONG" else 2.1;tpd=atr*(1.4*rru)
    sl=en-sld if cs=="LONG" else en+sld;tp=en+tpd if cs=="LONG" else en-tpd
    hr=HL_SHIELD.analyze_orderbook_and_tape(f"{coin}-USD",cs,tp)
    if not hr["ok"]:send(win,{"log":f"[{time.strftime('%H:%M:%S')}] 🚫 HL Shield {coin}: {', '.join(hr['reasons'])}"});continue
    tp=hr["adjusted_tp"];dd=(STATE["peak"]-STATE["bal"])/max(STATE["peak"],1.0)*100.0
    ru=round(STATE["bal"]*(RISK_PCT),2);nu=round(ru/max(sld/en,0.002),1)
    po={"coin":coin,"side":cs,"entry":en,"sl":sl,"tp":tp,"risk_u":ru,"notional_u":nu}
    STATE["positions"][coin]=po;STATE["pos"]=po;save_state(STATE)
    ic="🟢 LONG" if cs=="LONG" else "🔴 SHORT"
    send(win,{"sigTitle":f"{ic} {coin}-USD ({pv:.1f}%)","sigInfo":f"Vhod: ${en:.4f} - SL: ${sl:.4f} - TP: ${tp:.4f} - Poz: {len(STATE['positions'])}/{MAX_POS}","log":f"[{time.strftime('%H:%M:%S')}] ⚡ VHOD {coin} {cs} @ ${en:.4f} - {sm} - Vol: ${nu}","sound":1})
    TG_BOT.send_signal_with_chart(df5_m,coin,cs,en,sl,tp,pv,ru,nu,", ".join(hr["reasons"]))
   except Exception as e:print("[ERR]",e,flush=True)
  time.sleep(8)


TG_BOT.bind_live(STATE,LIVE_PROBS)
if __name__=="__main__":
 print("[SERVER] Starting J.A.R.V.I.S. V0+ TOP-30 24/7...")
 scan_loop(None)
