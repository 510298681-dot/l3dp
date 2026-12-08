# -*- coding: utf-8 -*-
"""生成离线自包含版 HTML（数据内嵌，可直接发给手机看）"""
import os, json, refresh
BASE=os.path.dirname(os.path.abspath(__file__))
def build(out):
    data=refresh.load_cache() or refresh.rebuild(True)
    html=open(os.path.join(BASE,"static","index.html"),encoding="utf-8").read()
    locks={}
    lp=os.path.join(BASE,"data","locks.json")
    if os.path.exists(lp):
        try: locks=json.load(open(lp,encoding="utf-8"))
        except Exception: locks={}
    html=html.replace("<script>\nvar SNAP", "<script>\nwindow.__SNAPSHOT__="+json.dumps(data,ensure_ascii=False)
                      +";\nwindow.__LOCKS__="+json.dumps(locks,ensure_ascii=False)+";\nvar SNAP")
    open(out,"w",encoding="utf-8").write(html)
    print("built",out,round(os.path.getsize(out)/1024,1),"KB")
if __name__=="__main__":
    import sys
    build(sys.argv[1] if len(sys.argv)>1 else os.path.join(BASE,"dist","index.html"))
