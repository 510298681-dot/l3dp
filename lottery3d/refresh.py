# -*- coding: utf-8 -*-
"""增量抓取 + 快照重建（定时器与手动刷新共用）"""
import os, csv, time, datetime as dt, json, traceback
import pandas as pd
from ingest import fetch_3d, fetch_p3, BASE
import core

def merge(game, rows):
    p=os.path.join(BASE,"raw","%s_history.csv"%game)
    old=pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
    new=pd.DataFrame(rows)
    if not len(new): return 0
    # issue 必须按字符串去重：CSV 读回是 int，接口给的是 str，混用会让 drop_duplicates 失效
    for df in (old, new):
        if len(df): df["issue"]=df["issue"].astype(str)
    if len(old): old=old.drop_duplicates(subset=["issue"],keep="last")
    df=pd.concat([old,new]).drop_duplicates(subset=["issue"],keep="last")
    df["issue"]=df["issue"].astype(int)
    df=df.sort_values(["year","seq"]).reset_index(drop=True)
    df.to_csv(p,index=False,encoding="utf-8")
    return len(df)-len(old)

def update(game):
    rows = fetch_3d() if game=="3d" else fetch_p3()
    added = merge(game, rows)
    return added

def rebuild(update_data=True, verbose=True):
    log=[]
    for g in ("3d","p3"):
        try:
            add = update(g) if update_data else 0
            core.snapshot(g)      # 触发计算校验
            log.append((g,"+%d"%add))
        except Exception as e:
            log.append((g,"ERR "+repr(e)))
            traceback.print_exc()
    out={g: core.snapshot(g) for g in ("3d","p3")}
    p=os.path.join(BASE,"cache","snapshot.json")
    os.makedirs(os.path.dirname(p),exist_ok=True)
    json.dump(out,open(p,"w",encoding="utf-8"),ensure_ascii=False)
    if verbose: print(dt.datetime.now().strftime("%H:%M:%S"),"rebuild",log)
    return out

def load_cache():
    p=os.path.join(BASE,"cache","snapshot.json")
    if os.path.exists(p):
        return json.load(open(p,encoding="utf-8"))
    return None

if __name__=="__main__":
    rebuild(True)
