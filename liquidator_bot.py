from web3 import Web3
from sim_helper import find_best_pair
import os,json,time,requests,urllib.request,urllib.parse
PK=os.environ.get("PK","")
CONTRACT=os.environ.get("CONTRACT","")
TG_TOKEN=os.environ.get("TG_TOKEN","")
TG_CHAT=os.environ.get("TG_CHAT","")
DRY_RUN=not bool(PK and CONTRACT)
d=chr(46);amp=chr(38);sess=requests.Session();fast_sess=requests.Session();seq_sess=requests.Session()
PUB="https://arb1"+d+"arbitrum"+d+"io/rpc"
FAST=os.environ.get("RPC_URL") or PUB
SEQ="https://arb1-sequencer"+d+"arbitrum"+d+"io/rpc"
w=Web3(Web3.HTTPProvider(FAST))
POOL="0x794a61358D6845594F94dc1DB02A252b5b4814aD"
MC3="0xcA11bde05977b3631167028862bE2a173976CA11"
BORROW="0xb3d084820fb1a9decffb176436bd02558d15fac9b0ddfed8c465bc7359d7dce0"
hot=[u for u,_,_ in json.load(open("hot_targets.json"))]
p_abi=[dict(inputs=[dict(name="u",type="address")],name="getUserAccountData",outputs=[dict(type="uint256")]*6,stateMutability="view",type="function")]
m_abi=[dict(inputs=[dict(components=[dict(name="target",type="address"),dict(name="allowFailure",type="bool"),dict(name="callData",type="bytes")],name="calls",type="tuple[]")],name="aggregate3",outputs=[dict(components=[dict(name="success",type="bool"),dict(name="returnData",type="bytes")],name="returnData",type="tuple[]")],stateMutability="view",type="function")]
p=w.eth.contract(address=POOL,abi=p_abi)
m=w.eth.contract(address=MC3,abi=m_abi)
def tg(msg):
 if not TG_TOKEN or not TG_CHAT: return
 try: urllib.request.urlopen(urllib.request.Request("https://tg-jarvis"+d+"bordenis926"+d+"workers"+d+"dev/bot"+TG_TOKEN+"/sendMessage?chat_id="+TG_CHAT+amp+"text="+urllib.parse.quote(msg),headers={"User-Agent":"Mozilla/5.0"}),timeout=6)
 except Exception: pass
def refresh_targets():
 global hot,CACHE
 try:
  b=w.eth.block_number
  logs=w.eth.get_logs(dict(fromBlock=b-200000,toBlock=b,address=POOL,topics=[BORROW]))
  cand=list(set(hot+[Web3.to_checksum_address("0x"+l["topics"][2].hex()[-40:]) for l in logs]))
  fresh=[]
  for k in range(0,len(cand),400):
   batch=cand[k:k+400]
   out=m.functions.aggregate3([(POOL,True,p.encode_abi("getUserAccountData",[u])) for u in batch]).call()
   for u,r in zip(batch,out):
    if r[0] and len(r[1])>=192:
     debt=int.from_bytes(r[1][32:64],"big")/1e8; hf=int.from_bytes(r[1][160:192],"big")/1e18
     if debt>100 and 0<hf<1.045: fresh.append((u,debt,hf))
  if fresh:
   fresh.sort(key=lambda x:x[2]); hot=[u for u,_,_ in fresh[:40]]
   for u in hot[:20]:
    if u not in CACHE: CACHE[u]=find_best_pair(u)
 except Exception: pass
TRIED={}; SHOTS=0; LAST_REF=time.time(); LAST_GAS=0; LAST_PING=0
CACHE={u:find_best_pair(u) for u in hot[:18]}
acc=w.eth.account.from_key(PK) if PK else None
NONCE=w.eth.get_transaction_count(acc.address) if acc else 0
GAS_PX=int(w.eth.gas_price*1.35)
liq=w.eth.contract(address=Web3.to_checksum_address(CONTRACT),abi=json.load(open("FlashLiquidator.json"))["abi"]) if CONTRACT else None
bal=round(w.eth.get_balance(acc.address)/1e18,5) if acc else 0
rp=[]; sp=[]
for _ in range(3):
 t0=time.time()
 try: fast_sess.post(FAST,json=dict(jsonrpc="2.0",method="eth_blockNumber",params=[],id=1),timeout=3); rp.append(round((time.time()-t0)*1000))
 except Exception: pass
 t0=time.time()
 try: seq_sess.post(SEQ,json=dict(jsonrpc="2.0",method="eth_chainId",params=[],id=1),timeout=3); sp.append(round((time.time()-t0)*1000))
 except Exception: pass
r_ping=min(rp) if rp else 999; s_ping=min(sp) if sp else 999
tg(f"[LIVE-SNIPER V3.1] 1.35x Gas + Cap 0.6Gwei + FreeSim! Alchemy({r_ping}ms) + Seq({s_ping}ms) - Gas: {bal} ETH")
while True:
 try:
  now=time.time()
  if now-LAST_GAS>3: GAS_PX=int(w.eth.gas_price*1.35); LAST_GAS=now
  if now-LAST_PING>20:
   try: seq_sess.post(SEQ,json=dict(jsonrpc="2.0",method="eth_chainId",params=[],id=1),timeout=2)
   except Exception: pass
   LAST_PING=now
  if now-LAST_REF>7200: refresh_targets(); LAST_REF=now
  raw=bytes.fromhex(sess.post(PUB,json=dict(jsonrpc="2.0",method="eth_call",params=[dict(to=MC3,data=m.encode_abi("aggregate3",[[(POOL,True,p.encode_abi("getUserAccountData",[u])) for u in hot]])),"latest"],id=1),timeout=5).json()["result"][2:])
  out=w.codec.decode(["(bool,bytes)[]"],raw)[0]
  for u,r in zip(hot,out):
   if r[0] and len(r[1])>=192:
    hf=int.from_bytes(r[1][160:192],"big")/1e18
    if 0<hf<1.0 and now-TRIED.get(u,0)>60 and SHOTS<12:
     TRIED[u]=now
     if GAS_PX>600000000: continue
     pair=CACHE.get(u) or find_best_pair(u)
     if not DRY_RUN and acc and liq and pair:
      call_data=liq.encode_abi("liquidate",[pair[0],pair[1],u,pair[2],pair[3],10000])
      sim_p=dict(to=liq.address,data=call_data); sim_p["from"]=acc.address
      sim=fast_sess.post(FAST,json=dict(jsonrpc="2.0",method="eth_call",params=[sim_p,"latest"],id=1),timeout=3).json()
      if "error" in sim:
       CACHE[u]=find_best_pair(u); continue
      SHOTS+=1
      tx=dict(to=liq.address,data=call_data,nonce=NONCE,gas=550000,gasPrice=GAS_PX,chainId=42161); tx["from"]=acc.address
      raw_tx="0x"+w.eth.account.sign_transaction(tx,PK).raw_transaction.hex()
      res_tx=seq_sess.post(SEQ,json=dict(jsonrpc="2.0",method="eth_sendRawTransaction",params=[raw_tx],id=1),timeout=4).json()
      if "result" in res_tx: NONCE+=1
      else: NONCE=w.eth.get_transaction_count(acc.address)
      tx_h=res_tx.get("result",str(res_tx))
      tg(f"[LIVE SHOT V3.1!] {u} HF={hf:.5f} TX={tx_h}")
 except Exception: time.sleep(0.5)
 time.sleep(0.12)