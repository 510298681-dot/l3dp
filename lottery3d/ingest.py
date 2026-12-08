# -*- coding: utf-8 -*-
"""官方数据抓取：福彩3D(中国福彩网) + 排列三(中国体彩网)"""
import requests, json, time, csv, os, random
BASE = os.path.dirname(os.path.abspath(__file__))

UA={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept":"application/json, text/plain, */*"}

def _get(url, params, referer, tries=5):
    h=dict(UA); h["Referer"]=referer
    for i in range(tries):
        try:
            r=requests.get(url, params=params, headers=h, timeout=30)
            if r.status_code==200 and r.text.strip().startswith("{"):
                return r.json()
        except Exception as e:
            pass
        time.sleep(1.2*(i+1)+random.random())
    raise RuntimeError("fetch failed: %s" % url)

def fetch_3d(page_size=100, max_pages=90):
    url="https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice"
    out=[]; seen=set()
    for pg in range(1, max_pages+1):
        p={"name":"3d","issueCount":"","issueStart":"","issueEnd":"",
           "dayStart":"2004-01-01","dayEnd":"2030-01-01","pageNo":pg,"pageSize":page_size,"week":"","systemType":"PC"}
        j=_get(url,p,"https://www.cwl.gov.cn/")
        res=j.get("result") or []
        if not res: break
        for it in res:
            code=it["code"]; digits=[int(x) for x in it["red"].split(",")]
            if code in seen: continue
            seen.add(code)
            out.append({"game":"3d","issue":code,"year":int(code[:4]),"seq":int(code[4:]),
                        "date":it["date"][:10],"d1":digits[0],"d2":digits[1],"d3":digits[2]})
        if len(res)<page_size: break
        time.sleep(0.7)
    return out

def fetch_p3(page_size=100, max_pages=90):
    url="https://webapi.sporttery.cn/gateway/lottery/getHistoryPageListV1.qry"
    out=[]; seen=set()
    for pg in range(1, max_pages+1):
        p={"gameNo":"35","provinceId":"0","pageSize":page_size,"isVerify":"1","pageNo":pg}
        j=_get(url,p,"https://www.sporttery.cn/")
        v=j.get("value") or {}
        lst=v.get("list") or []
        if not lst: break
        for it in lst:
            num=it["lotteryDrawNum"]
            if num in seen: continue
            seen.add(num)
            yr=2000+int(num[:-3]); seq=int(num[-3:])
            digits=[int(x) for x in it["lotteryDrawResult"].split()]
            out.append({"game":"p3","issue":"20%02d%03d"%(yr-2000,seq),"year":yr,"seq":seq,
                        "date":it["lotteryDrawTime"][:10],"d1":digits[0],"d2":digits[1],"d3":digits[2]})
        if pg>=int(v.get("pages") or 1): break
        time.sleep(0.7)
    return out

if __name__=="__main__":
    base=os.path.dirname(os.path.abspath(__file__))
    for name,fn in (("3d",fetch_3d),("p3",fetch_p3)):
        rows=fn()
        rows.sort(key=lambda r:(r["year"],r["seq"]))
        path=os.path.join(base,"raw","%s_history.csv"%name)
        with open(path,"w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=["game","issue","year","seq","date","d1","d2","d3"])
            w.writeheader(); w.writerows(rows)
        print(name,"rows",len(rows),rows[0]["issue"],rows[-1]["issue"],rows[-1]["date"])
