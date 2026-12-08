# -*- coding: utf-8 -*-
"""福彩3D / 排列三 概率建模 + 结构分析 + 回测引擎 (v2)"""
import numpy as np, pandas as pd, math
from collections import defaultdict

ALPHA, FREQ_WIN, M1_WIN, M2_WIN, STRUCT_WIN = 0.988, 180, 700, 1600, 480
PRIOR_FREQ, PRIOR_MK = 2.2, 1.6

_ALL = np.array([[a,b,c] for a in range(10) for b in range(10) for c in range(10)], dtype=np.int16)
_IDX = {(a,b,c): k for k,(a,b,c) in enumerate(_ALL.tolist())}
_SUM  = _ALL.sum(1); _SPAN = _ALL.max(1)-_ALL.min(1)
_FORM = np.array([0 if len(set(r))==1 else (1 if len(set(r))==2 else 2) for r in _ALL.tolist()])
_ODD  = (_ALL%2).sum(1); _BIG = (_ALL>=5).sum(1)
def _n(v):
    v=np.asarray(v,float); s=v.sum(); return v/s if s>0 else np.ones_like(v)/len(v)
U_SUM=_n(np.bincount(_SUM,minlength=28)); U_SPAN=_n(np.bincount(_SPAN,minlength=10))
U_FORM=_n(np.bincount(_FORM,minlength=3)); U_ODD=_n(np.bincount(_ODD,minlength=4)); U_BIG=_n(np.bincount(_BIG,minlength=4))

class Draws:
    def __init__(self, df):
        self.df=df.reset_index(drop=True); self.d=self.df[["d1","d2","d3"]].values.astype(np.int16)
        self.sum=self.d.sum(1); self.span=self.d.max(1)-self.d.min(1)
        self.form=np.array([0 if len(set(r))==1 else (1 if len(set(r))==2 else 2) for r in self.d.tolist()])
        self.odd=(self.d%2).sum(1); self.big=(self.d>=5).sum(1)
        self.issue=self.df["issue"].astype(str).tolist(); self.date=self.df["date"].astype(str).tolist()
        self.T=len(self.d)

    def pos_models(self,i,p):
        dd=self.d[:i,p]; n=len(dd)
        w=ALPHA**np.arange(n-1,-1,-1); w=w[-FREQ_WIN:]; seg=dd[-len(w):]
        cnt=np.bincount(seg,weights=w,minlength=10)+PRIOR_FREQ
        gaps=np.zeros(10); avg=np.zeros(10)
        for g in range(10):
            pos=np.where(dd==g)[0]
            gaps[g]=(n-1-pos[-1]) if len(pos) else n
            avg[g]=np.mean(np.diff(pos)) if len(pos)>2 else 10.0
        avg=np.clip(avg,3,40)
        # 遗漏压力：温和，压缩在 [0.8,1.35]
        press=np.ones(10)
        p_freq=_n(cnt*press**0.6)
        s=dd[-M1_WIN:]; T=np.full((10,10),PRIOR_MK)
        for k in range(1,len(s)): T[s[k-1],s[k]]+=1
        p_m1=_n(T[s[-1]])
        s2=dd[-M2_WIN:]; T2=np.full((10,10,10),PRIOR_MK)
        for k in range(2,len(s2)): T2[s2[k-2],s2[k-1],s2[k]]+=1
        p_m2=_n(T2[s2[-2],s2[-1]])
        return dict(freq=p_freq,m1=p_m1,m2=p_m2,gaps=gaps,avg=avg,last=int(dd[-1]) if n else 0)

    def struct_model(self,i):
        lo=max(0,i-STRUCT_WIN); seg=slice(lo,i); m=i-lo
        w=ALPHA**np.arange(m-1,-1,-1)
        def mix(arr,lo_,hi,unif,prior=3.0,beta=0.40):
            c=np.bincount(arr[seg]-lo_,weights=w,minlength=hi-lo_+1)+prior
            return _n(_n(c)*(1-beta)+unif*beta)
        return dict(sum=mix(self.sum,0,27,U_SUM),
                    span=mix(self.span,0,9,U_SPAN,2.0),
                    form=mix(self.form,0,2,U_FORM,6.0,0.55),
                    odd=mix(self.odd,0,3,U_ODD,4.0,0.55),
                    big=mix(self.big,0,3,U_BIG,4.0,0.55))

DEFAULT_W={"freq":0.45,"m1":0.25,"m2":0.18,"tail":0.12}
def blend(parts,w):
    return _n(sum(parts[k]*w[k] for k in w))

def search_weights(dr,val=150):
    cands=[]
    for wf in (0.40,0.50,0.60,0.70):
        for w2 in (0.0,0.15,0.30):
            s=wf+w2; cands.append({"freq":wf/s,"m1":0.0,"m2":w2/s})
            for w1 in (0.15,0.25,0.35):
                s=wf+w1+w2; cands.append({"freq":wf/s,"m1":w1/s,"m2":w2/s})
    T=dr.T; start=max(M2_WIN+5,T-val); tests=list(range(start,T))
    cache={i:[dr.pos_models(i,p) for p in range(3)] for i in tests}
    best=(None,1e18)
    for w in cands:
        ll=sum(-math.log(max(blend(cache[i][p],w)[dr.d[i,p]],1e-9)) for i in tests for p in range(3))
        if ll<best[1]: best=(w,ll)
    return best[0],best[1]/(len(tests)*3)

def digit_probs(dr,i,w,p): return blend(dr.pos_models(i,p),w)

STRUCT_W={"sum":0.30,"span":0.18,"form":0.16,"odd":0.14,"big":0.14}
def candidate_scores(dr,i,w):
    P=[digit_probs(dr,i,w,p) for p in range(3)]; st=dr.struct_model(i)
    logp=(np.log(np.clip(P[0][_ALL[:,0]],1e-9,1))+np.log(np.clip(P[1][_ALL[:,1]],1e-9,1))
          +np.log(np.clip(P[2][_ALL[:,2]],1e-9,1)))
    def lr(a,b): return np.clip(np.log(np.clip(a,1e-9,None)/np.clip(b,1e-9,None)),-1.2,1.2)
    logr=(STRUCT_W["sum"]*lr(st["sum"][_SUM],U_SUM[_SUM])
         +STRUCT_W["span"]*lr(st["span"][_SPAN],U_SPAN[_SPAN])
         +STRUCT_W["form"]*lr(st["form"][_FORM],U_FORM[_FORM])
         +STRUCT_W["odd"]*lr(st["odd"][_ODD],U_ODD[_ODD])
         +STRUCT_W["big"]*lr(st["big"][_BIG],U_BIG[_BIG]))
    sc=logp+logr
    return sc,P,st

def pick(dr,i,w,topn=2):
    sc,P,st=candidate_scores(dr,i,w)
    p=_n(np.exp(sc-np.max(sc)))
    order=np.argsort(-sc)
    nums=[{"n":"%03d"%k,"p":float(p[k])} for k in order[:10]]
    # 组选聚合
    agg=defaultdict(float)
    for k in order: agg["".join(map(str,sorted(_ALL[k].tolist())))]+=p[k]
    grp=sorted(agg.items(),key=lambda x:-x[1])[:4]
    grp_out=[{"n":k,"p":float(v),"form":("豹子" if len(set(k))==1 else ("组三" if len(set(k))==2 else "组六"))} for k,v in grp]
    kan=[]
    for q in range(3):
        o=np.argsort(-P[q]); kan.append({"pos":q+1,"top":[int(o[0]),int(o[1])],
                                         "kill":int(o[-1]),"p1":float(P[q][o[0]]),"p2":float(P[q][o[1]])})
    diag=dr.pos_models(i,0)
    srt=np.argsort(-st["sum"])
    return dict(nums=nums, best={"nums":["%03d"%k for k in order[:topn]],
                                 "probs":[float(p[k]) for k in order[:topn]],
                                 "rank":["%03d"%k for k in order[:8]]},
                group=grp_out, kan=kan,
                sum_top=[int(x) for x in srt[:6]],
                span_top=[int(x) for x in np.argsort(-st["span"])[:4]],
                form={k:float(v) for k,v in zip(["豹子","组三","组六"],[st["form"][0],st["form"][1],st["form"][2]])},
                odd_top=[int(x) for x in np.argsort(-st["odd"])[:2]],
                big_top=[int(x) for x in np.argsort(-st["big"])[:2]],
                hot=sorted(range(10),key=lambda g:-P[0][g])[:5],
                gaps={str(g):int(diag["gaps"][g]) for g in range(10)},
                probs=P)

def backtest(dr,w,n=240,topk=(1,2,3)):
    T=dr.T; start=max(M2_WIN+5,T-n); r={f"直选@{k}":0 for k in topk}; r.update({"组选@2":0,"独胆1":0,"双胆":0,"n":0})
    ll=0.0; base=0.0
    for i in range(start,T):
        sc,P,st=candidate_scores(dr,i,w); p=_n(np.exp(sc-np.max(sc)))
        order=np.argsort(-sc); actual=int(dr.d[i]@np.array([100,10,1])); r["n"]+=1
        for k in topk:
            if actual in order[:k].tolist(): r[f"直选@{k}"]+=1
        A="".join(map(str,sorted(dr.d[i].tolist())))
        gsort=sorted([(("".join(map(str,sorted(_ALL[k].tolist())))),p[k]) for k in order],key=lambda x:-x[1])[:6]
        if A in [g for g,_ in gsort[:2]]: r["组选@2"]+=1
        for q in range(3):
            ll-=math.log(max(P[q][dr.d[i,q]],1e-9)); base-=math.log(0.1)
            o=np.argsort(-P[q])
            if dr.d[i,q]==o[0]: r["独胆1"]+=1
            if dr.d[i,q] in o[:2]: r["双胆"]+=1
    r["logloss"]=ll/(r["n"]*3); r["基线logloss"]=base/(r["n"]*3)
    r["期望_直选1"]=r["n"]*1/1000; r["期望_组选2"]=r["n"]*12/1000
    return r

def stats(dr, recent=30):
    from scipy.stats import chisquare
    T=dr.T; out={}
    pos=[]
    for q in range(3):
        c=np.bincount(dr.d[-400:,q],minlength=10).astype(float)
        chi,pv=chisquare(c)
        pos.append({"pos":q+1,"chi2":round(float(chi),2),"p":round(float(pv),3),
                    "count":np.bincount(dr.d[-recent:,q],minlength=10).tolist()})
    n=min(400,T)
    cs=np.bincount(dr.sum[-n:],minlength=28).astype(float)
    chi,pv=chisquare(cs, U_SUM*n)
    cs2=np.bincount(dr.span[-n:],minlength=10).astype(float)
    chi2_,pv2=chisquare(cs2, U_SPAN*n)
    cf=np.bincount(dr.form[-n:],minlength=3).astype(float)
    chi3,pv3=chisquare(cf, U_FORM*n)
    out["pos"]=pos
    out["sum_test"]={"chi2":round(float(chi),2),"p":round(float(pv),3),"n":int(n)}
    out["span_test"]={"chi2":round(float(chi2_),2),"p":round(float(pv2),3)}
    out["form_test"]={"chi2":round(float(chi3),2),"p":round(float(pv3),3)}
    out["form_recent"]={"豹子":int((dr.form[-recent:]==0).sum()),"组三":int((dr.form[-recent:]==1).sum()),"组六":int((dr.form[-recent:]==2).sum())}
    out["form_all"]={k:round(float(v),3) for k,v in zip(["豹子","组三","组六"],np.bincount(dr.form,minlength=3)/T)}
    out["repeat_rate"]=round(float(np.mean([len(set(r))<3 for r in dr.d[-200:].tolist()])),3)
    out["consec_rate"]=round(float(np.mean([(max(r)-min(r))==2 and len(set(r))==3 for r in dr.d[-200:].tolist()])),3)
    hc=[{"d":g,"n":int((dr.d[-recent:]==g).sum())} for g in range(10)]
    out["cold30"]=sorted(hc,key=lambda x:x["n"])[:3]
    out["hot30_list"]=sorted(hc,key=lambda x:-x["n"])[:3]
    gapd={}
    for g in range(10):
        idx=np.where((dr.d==g).any(1))[0]
        gapd[g]=int(T-1-idx[-1]) if len(idx) else T
    out["gap"]={str(g):gapd[g] for g in range(10)}
    # 分位置遗漏压力（单位置理论均值 10 期）
    press=[]
    for q in range(3):
        for g in range(10):
            idx=np.where(dr.d[:,q]==g)[0]
            gp=int(T-1-idx[-1]) if len(idx) else T
            if gp>=18: press.append({"pos":q+1,"d":g,"gap":gp,"ratio":round(gp/10,1)})
    press.sort(key=lambda x:-x["gap"])
    out["gap_pressure"]=press[:6]
    out["avg_gap"]=10
    return out

def calibrate(dr,w,val=150):
    T=dr.T; start=max(M2_WIN+5,T-val); best=(1e18,0.0)
    for lam in (0.0,0.1,0.2,0.3,0.5,0.7,1.0):
        ll=0.0
        for i in range(start,T):
            for q in range(3):
                pv=(1-lam)*0.1+lam*digit_probs(dr,i,w,q)
                ll-=math.log(max(pv[dr.d[i,q]],1e-9))
        ll/=(T-start)*3
        if ll<best[0]: best=(ll,lam)
    return best[1],best[0]

POOL_TOPK=4
def pick2(dr,i,w,topn=2):
    sc,P,st=candidate_scores(dr,i,w)
    raw=_n(np.exp(sc-np.max(sc)))
    tops=[set(np.argsort(-P[q])[:POOL_TOPK].tolist()) for q in range(3)]
    rk=[{int(d):r for r,d in enumerate(np.argsort(-P[q]))} for q in range(3)]
    cands=[k for k in range(1000)
           if _FORM[k]==2 and rk[0][int(_ALL[k,0])]<=3 and rk[1][int(_ALL[k,1])]<=3 and rk[2][int(_ALL[k,2])]<=3
           and (rk[0][int(_ALL[k,0])]+rk[1][int(_ALL[k,1])]+rk[2][int(_ALL[k,2])])<=6]
    cands.sort(key=lambda k:-sc[k])
    sel=[]; used=set()
    for k in cands:
        key="".join(map(str,sorted(_ALL[k].tolist())))
        if key in used: continue
        used.add(key); sel.append(k)
        if len(sel)>=3: break
    sel=sel[:topn]
    smin=min(sc[k] for k in cands); smax=max(sc[k] for k in cands)
    def rating(k): return round(10*(sc[k]-smin)/max(smax-smin,1e-9),1)
    agg=defaultdict(float)
    for k in range(1000): agg["".join(map(str,sorted(_ALL[k].tolist())))]+=raw[k]
    # 组选直接从精选号码推导（保证与精选一致），再补 1 个次优
    keys=["".join(map(str,sorted(_ALL[k].tolist()))) for k in sel[:3]]
    best_alt=max(((g,v) for g,v in agg.items() if g not in keys),key=lambda x:x[1],default=None)
    if best_alt: keys.append(best_alt[0])
    grp_out=[{"n":g,"lift":round(agg[g]/0.006,2),
              "form":("豹子" if len(set(g))==1 else ("组三" if len(set(g))==2 else "组六"))} for g in keys]
    kan=[]
    for q in range(3):
        o=np.argsort(-P[q]); kan.append({"pos":q+1,"top":[int(o[0]),int(o[1])],
                                         "kill":int(o[-1]),
                                         "hot1":round(float(P[q][o[0]])/0.1,2),
                                         "hot2":round(float(P[q][o[1]])/0.1,2),
                                         "cold":round(float(P[q][o[-1]])/0.1,2)})
    srt=np.argsort(-st["sum"]); srt2=np.argsort(-st["span"])
    return dict(best={"nums":["%03d"%k for k in sel],
                      "rating":[rating(k) for k in sel],
                      "form":[("组三" if _FORM[k]==1 else "组六") for k in sel],
                      "lift":[round(float(raw[k])/0.001,2) for k in sel]},
                group=grp_out, kan=kan,
                sum_top=[int(x) for x in srt[:6]],
                sum_lift=[round(float(st["sum"][x]*100),1) for x in srt[:6]],
                span_top=[int(x) for x in srt2[:4]],
                span_lift=[round(float(st["span"][x]*100),1) for x in srt2[:4]],
                form={"豹子":round(float(st["form"][0]*100),1),"组三":round(float(st["form"][1]*100),1),"组六":round(float(st["form"][2]*100),1)},
                odd_top=[int(x) for x in np.argsort(-st["odd"])[:2]],
                big_top=[int(x) for x in np.argsort(-st["big"])[:2]],
                probs=[{str(g):round(float(P[q][g])/0.1,2) for g in range(10)} for q in range(3)],
                gaps={str(g):int(dr.pos_models(i,0)["gaps"][g]) for g in range(10)})

# ---------------- 策略擂台：多策略同场走查 ----------------
def _prob_hot(dr,i,p):
    return dr.pos_models(i,p)["freq"]

def _prob_gap(dr,i,p):
    pm=dr.pos_models(i,p)
    base=np.clip(1.0+0.55*((pm["gaps"]/pm["avg"])-1.0),0.3,2.5)
    return _n(base)

def _cand_from_probs(dr,i,P):
    st=dr.struct_model(i)
    logp=(np.log(np.clip(P[0][_ALL[:,0]],1e-9,1))+np.log(np.clip(P[1][_ALL[:,1]],1e-9,1))
          +np.log(np.clip(P[2][_ALL[:,2]],1e-9,1)))
    def lr(a,b): return np.clip(np.log(np.clip(a,1e-9,None)/np.clip(b,1e-9,None)),-1.2,1.2)
    logr=(STRUCT_W["sum"]*lr(st["sum"][_SUM],U_SUM[_SUM])+STRUCT_W["span"]*lr(st["span"][_SPAN],U_SPAN[_SPAN])
         +STRUCT_W["form"]*lr(st["form"][_FORM],U_FORM[_FORM])+STRUCT_W["odd"]*lr(st["odd"][_ODD],U_ODD[_ODD])
         +STRUCT_W["big"]*lr(st["big"][_BIG],U_BIG[_BIG]))
    return logp+logr,P

def _topN(sc, sel_n=2):
    order=np.argsort(-sc); sel=[]; used=set()
    for k in order:
        if _FORM[k]!=2: continue
        key="".join(map(str,sorted(_ALL[k].tolist())))
        if key in used: continue
        used.add(key); sel.append(k)
        if len(sel)>=sel_n: break
    return sel

def backtest_strategy(dr,w,n=240):
    T=dr.T; start=max(M2_WIN+5,T-n); out={}
    acc={k:{"direct":0,"group":0} for k in ("blend","hot","gap","random")}
    for i in range(start,T):
        actual=int(dr.d[i]@np.array([100,10,1])); akey="".join(map(str,sorted(dr.d[i].tolist())))
        sc,P,st=candidate_scores(dr,i,w); order=np.argsort(-sc)
        sel=_topN(sc,2)
        got={g for g in ["".join(map(str,sorted(_ALL[k].tolist()))) for k in sel]}
        acc["blend"]["direct"]+=int(actual in sel); acc["blend"]["group"]+=int(akey in got)
        sc2,P2=_cand_from_probs(dr,i,[_prob_hot(dr,i,q) for q in range(3)]); sel2=_topN(sc2,2)
        got2={g for g in ["".join(map(str,sorted(_ALL[k].tolist()))) for k in sel2]}
        acc["hot"]["direct"]+=int(actual in sel2); acc["hot"]["group"]+=int(akey in got2)
        sc3,P3=_cand_from_probs(dr,i,[_prob_gap(dr,i,q) for q in range(3)]); sel3=_topN(sc3,2)
        got3={g for g in ["".join(map(str,sorted(_ALL[k].tolist()))) for k in sel3]}
        acc["gap"]["direct"]+=int(actual in sel3); acc["gap"]["group"]+=int(akey in got3)
    for k in acc:
        acc[k]["n"]=T-start
    acc["random"]["direct"]=round((T-start)*2/1000,2)
    acc["random"]["group"]=round((T-start)*12/1000,2)
    return acc

# ---------------- 账本：逐期回放 2 注直选，算真实盈亏 ----------------
def book(dr,w,n=60):
    """每期按本期模型给 2 注直选（成本 4 元），命中直选 1040 / 组选6 173 / 组选3 346"""
    start=max(M2_WIN+5,dr.T-n); rows=[]; cum=0.0; inv=0.0; ret=0.0
    hit_d=hit_g=0; streak=0; max_streak=0
    for i in range(start,dr.T):
        pk=pick2(dr,i,w,2)
        nums=pk["best"]["nums"]; cost=2.0*len(nums)
        actual="%03d"%int(dr.d[i]@np.array([100,10,1]))
        akey="".join(map(str,sorted(dr.d[i].tolist())))
        win=0.0; kind=""
        if actual in nums: win=1040.0; kind="直选"; hit_d+=1; streak=0
        else:
            for n2 in nums:
                if "".join(map(str,sorted(n2)))==akey:
                    win=346.0 if len(set(n2))==2 else 173.0; kind="组选"; hit_g+=1; break
            if win==0: streak+=1; max_streak=max(max_streak,streak)
        cum+=win-cost; inv+=cost; ret+=win
        rows.append({"issue":dr.issue[i],"actual":actual,"nums":nums,
                     "cost":cost,"win":win,"kind":kind,"cum":round(cum,2)})
    return {"rows":rows,"n":len(rows),"invest":round(inv,2),"return":round(ret,2),
            "profit":round(ret-inv,2),"roi":round((ret/inv-1)*100,1) if inv else 0.0,
            "hit_direct":hit_d,"hit_group":hit_g,
            "streak":streak,"max_streak":max_streak,
            "basis":"回放口径：每期用当期模型给 2 注直选、成本 4 元，命中按官方奖金结算"}
