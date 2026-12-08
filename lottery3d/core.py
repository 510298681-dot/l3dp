# -*- coding: utf-8 -*-
"""数据装载 / 快照生成（供 API 与静态页共用）"""
import os, json, time, datetime as dt, pandas as pd, numpy as np
import engine, rulebook

BASE=os.path.dirname(os.path.abspath(__file__))
GAMES={"3d":{"name":"福彩3D","short":"3D","src":"中国福利彩票官网","color":"#e8b44a",
             "close":"20:30","draw":"21:15","close_note":"多数省份 20:30 期结（辽宁等省 20:45）"},
       "p3":{"name":"排列三","short":"排列3","src":"中国体育彩票官网","color":"#4aa8e8",
             "close":"21:00","draw":"21:25","close_note":"全国统一 21:00 截止销售"}}
PRIZES={"直选":1040,"组选3":346,"组选6":173}   # 单注 2 元
CLOSE_H,CLOSE_M = 20,30
DRAW_H,DRAW_M   = 21,15

def load(game):
    p=os.path.join(BASE,"raw","%s_history.csv"%game)
    df=pd.read_csv(p)
    # 关键：历史上曾因并发/重复落盘出现每期双行，直接进引擎会让滑动窗口缩水一半
    df=df.drop_duplicates(subset=["issue"],keep="last").sort_values(["year","seq"]).reset_index(drop=True)
    return engine.Draws(df)

def next_issue(dr):
    y=dr.df["year"].iloc[-1]; s=int(dr.df["seq"].iloc[-1])
    last_date=dt.date.fromisoformat(dr.date[-1])
    nxt=last_date+dt.timedelta(days=1)
    if nxt.year!=y: return "20%02d001"%(nxt.year-2000), nxt
    return "20%02d%03d"%(y-2000,s+1), nxt

def review(game,dr,w):
    """复盘：用上一期之前的全部数据重算预测，与真实开奖对照"""
    if dr.T<10: return None
    i=dr.T-1
    pk=engine.pick2(dr,i,w,2)
    actual=dr.d[i]; num=int(actual@np.array([100,10,1]))
    anum="%03d"%num; akey="".join(map(str,sorted(actual.tolist())))
    direct = anum in pk["best"]["nums"]
    group  = akey in [g["n"] for g in pk["group"][:1]]
    pos_hit=[int(actual[q]) in pk["kan"][q]["top"] for q in range(3)]
    rec={"issue":dr.issue[i],"date":dr.date[i],"actual":anum,
            "sum":int(dr.sum[i]),"span":int(dr.span[i]),
            "pred":pk["best"]["nums"],"pred_group":[g["n"] for g in pk["group"][:2]],
            "direct":bool(direct),"group":bool(group),
            "pos_hit":pos_hit,"n_hit":int(sum(pos_hit))}
    L=_load_locks().get("%s|%s"%(game,rec["issue"]))
    if L:
        rec["pred_recalc"]=rec["pred"]
        rec["pred"]=L["best"]["nums"]
        rec["pred_group"]=[x["n"] for x in L["group"][:2]]
        rec["direct"]=anum in L["best"]["nums"]
        rec["group"]=akey in [x["n"] for x in L["group"][:1]]
        rec["from_lock"]=True
    return rec

LOCK_PATH=os.path.join(BASE,"data","locks.json")
def _load_locks():
    import json as _j
    try: return _j.load(open(LOCK_PATH,encoding="utf-8"))
    except Exception: return {}

def _save_locks(locks):
    import json as _j
    os.makedirs(os.path.dirname(LOCK_PATH),exist_ok=True)
    # 只保留最近 120 条，避免文件无限增长
    ks=sorted(locks.keys(),reverse=True)[:120]
    _j.dump({k:locks[k] for k in ks},open(LOCK_PATH,"w",encoding="utf-8"),ensure_ascii=False,indent=1)

def _apply_lock(game, dr, pk, ni, nd):
    """19:00 定稿锁号：同一期号码写死。开奖后自动进入下一期，不再覆盖当天已开的期。"""
    now=dt.datetime.now()
    if now.hour*60+now.minute < 19*60: return pk          # 未到出盘时间
    if nd!=now.date(): return pk                          # 已是明天/昨天那期，不锁
    key="%s|%s"%(game,ni)
    locks=_load_locks()
    if key in locks:
        L=locks[key]
        pk["best"]={"nums":L["best"]["nums"],"rating":L["best"]["rating"],
                    "form":L["best"]["form"],"lift":L["best"]["lift"]}
        pk["group"]=L["group"]
    else:
        locks[key]={"issue":ni,"date":nd.isoformat(),"ts":now.strftime("%Y-%m-%d %H:%M:%S"),
                    "best":{"nums":pk["best"]["nums"],"rating":pk["best"]["rating"],
                            "form":pk["best"]["form"],"lift":pk["best"]["lift"]},
                    "group":pk["group"]}
        _save_locks(locks)
    return pk

def snapshot(game, w=None, lam=None):
    dr=load(game)
    if w is None:
        w,_=engine.search_weights(dr,150)
    if lam is None:
        lam,cal_ll=engine.calibrate(dr,w,150)
    else:
        cal_ll=engine.calibrate(dr,w,150)[1]
    pk=engine.pick2(dr,dr.T,w,2)
    bt=engine.backtest(dr,w,200)
    st=engine.stats(dr)
    ni,nd=next_issue(dr)
    pk=_apply_lock(game,dr,pk,ni,nd)
    last=dr.T-1
    return {
      "meta":{"game":game,"name":GAMES[game]["name"],"src":GAMES[game]["src"],
              "updated":dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
              "count":dr.T,"first":dr.issue[0],"last":dr.issue[-1],
              "close":GAMES[game]["close"],"draw":GAMES[game]["draw"],
              "close_note":GAMES[game]["close_note"]},
      "latest":{"issue":dr.issue[last],"date":dr.date[last],
                "digits":[int(x) for x in dr.d[last]],
                "num":"%03d"%int(dr.d[last]@np.array([100,10,1])),
                "sum":int(dr.sum[last]),"span":int(dr.span[last]),
                "form":["豹子","组三","组六"][int(dr.form[last])]},
      "next":{"issue":ni,"date":nd.isoformat(),"close":GAMES[game]["close"],"draw":GAMES[game]["draw"]},
      "pick":{"best":pk["best"],"group":pk["group"],"kan":pk["kan"],
              "sum_top":pk["sum_top"],"sum_lift":pk["sum_lift"],
              "span_top":pk["span_top"],"span_lift":pk["span_lift"],
              "form":pk["form"],"odd_top":pk["odd_top"],"big_top":pk["big_top"],
              "probs":pk["probs"],"gaps":pk["gaps"]},
      "stats":st,"backtest":bt,"review":review(game,dr,w), "rules":rulebook.build(game,dr),
      "book":engine.book(dr,w,60),
      "strategies":engine.backtest_strategy(dr,w,200),
      "prizes":PRIZES,
      "history":[{"issue":dr.issue[i],"date":dr.date[i],"num":"%03d"%int(dr.d[i]@np.array([100,10,1]))}
                 for i in range(max(0,dr.T-400),dr.T)],
      "model":{"weights":{k:round(v,3) for k,v in w.items()},
               "lam":lam,"baseline_ll":2.3026,"val_ll":round(cal_ll,4)},
      "recent":[{"issue":dr.issue[i],"date":dr.date[i],"num":"%03d"%int(dr.d[i]@np.array([100,10,1])),
                 "sum":int(dr.sum[i]),"span":int(dr.span[i]),
                 "form":["豹子","组三","组六"][int(dr.form[i])]}
                for i in range(max(0,dr.T-20),dr.T)],
    }

if __name__=="__main__":
    out={}
    for g in GAMES:
        t=time.time(); out[g]=snapshot(g); print(g,"ok",round(time.time()-t,2),"s")
    p=os.path.join(BASE,"cache","snapshot.json"); os.makedirs(os.path.dirname(p),exist_ok=True)
    json.dump(out,open(p,"w",encoding="utf-8"),ensure_ascii=False)
    print("saved",p)
