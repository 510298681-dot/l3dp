"""规则经验库：全部条目由真实历史期数据算出，标注样本量，不做预测承诺。"""
import numpy as np

FORM_NAMES = ["豹子", "组三", "组六"]


def _pc(x, n):
    return "%.1f%%" % (100.0 * x / n) if n else "—"


def _gap(digits, pos, v):
    """某位数字 v 当前遗漏期数（向上找到最近一次出现）"""
    for i in range(len(digits) - 1, -1, -1):
        if int(digits[i][pos]) == v:
            return len(digits) - 1 - i
    return len(digits)


def build(game, dr):
    T = dr.T
    d = np.asarray(dr.d, dtype=int)          # T x 3
    s = np.asarray(dr.sum, dtype=int)
    sp = np.asarray(dr.span, dtype=int)
    f = np.asarray(dr.form, dtype=int)
    recent = slice(max(0, T - 180), T)

    # ---- 和值 ----
    cs = np.bincount(s, minlength=28) / T
    top_sum = np.argsort(cs)[-3:][::-1]
    mid_all = float(((s >= 9) & (s <= 18)).sum()) / T
    mid_r = float(((s[recent] >= 9) & (s[recent] <= 18)).sum()) / (T - recent.start)
    cur_mid_run = 0
    for v in s[::-1]:
        if 9 <= v <= 18:
            cur_mid_run += 1
        else:
            break

    # ---- 跨度 ----
    csp = np.bincount(sp, minlength=10) / T
    top_span = np.argsort(csp)[-3:][::-1]
    sp_all = float(((sp >= 5) & (sp <= 9)).sum()) / T
    sp_r = float(((sp[recent] >= 5) & (sp[recent] <= 9)).sum()) / (T - recent.start)

    # ---- 形态 ----
    f_all = [float((f == k).sum()) / T for k in range(3)]
    f_r = [float((f[recent] == k).sum()) / (T - recent.start) for k in range(3)]
    idx = np.where(f == 1)[0]
    gap3 = float(np.diff(idx).mean()) if len(idx) > 1 else 0
    max_run3 = 0
    run = 0
    for v in f:
        run = run + 1 if v == 1 else 0
        max_run3 = max(max_run3, run)

    # ---- 大小 / 单双 ----
    big = (d >= 5).sum(axis=1)
    odd = (d % 2 == 1).sum(axis=1)
    big_dist = [float((big == k).sum()) / T for k in range(4)]
    odd_dist = [float((odd == k).sum()) / T for k in range(4)]

    # ---- 位置冷热 ----
    pos_blocks = []
    for p, name in enumerate(["百位", "十位", "个位"]):
        last30 = d[max(0, T - 30):, p]
        cnt30 = np.bincount(last30, minlength=10)
        # 并列时统一取小号（与手机端 JS 口径一致）
        hot = sorted(range(10), key=lambda v: (-int(cnt30[v]), v))[:2]
        cold = sorted(range(10), key=lambda v: (int(cnt30[v]), v))[:2]
        pos_blocks.append({
            "name": name,
            "hot": [(int(h), int(cnt30[h])) for h in hot],
            "cold": [(int(c), int(cnt30[c])) for c in cold],
            "gap": [(v, _gap(d, p, v)) for v in np.argsort(cnt30)[:2]],
        })

    # ---- 重号 / 连号 ----
    redo = []
    for i in range(1, T):
        redo.append(len(set(d[i].tolist()) & set(d[i - 1].tolist())))
    redo_dist = [float(np.sum(np.array(redo) == k)) / len(redo) for k in range(4)]
    pair = 0
    for row in d:
        a = sorted(row.tolist())
        if (a[1] - a[0] == 1) or (a[2] - a[1] == 1):
            pair += 1
    pair_pc = float(pair) / T

    # ---- 和值尾 ----
    tw = np.bincount(s % 10, minlength=10) / T

    blocks = [
        {"t": "和值", "d": "三位相加，3D 与排列三同规则", "items": [
            {"k": "和值 9–18 覆盖", "v": _pc(mid_all * T, T), "h": "近 180 期 " + _pc(mid_r * 180, 180)},
            {"k": "最常和值", "v": " / ".join("%d（%s）" % (int(x), _pc(cs[x] * T, T)) for x in top_sum), "h": "all"},
            {"k": "当前连开中段", "v": "%d 期" % cur_mid_run, "h": "和值落在 9–18 的连续期数"},
        ]},
        {"t": "跨度", "d": "最大数字减最小数字", "items": [
            {"k": "跨度 5–9 覆盖", "v": _pc(sp_all * T, T), "h": "近 180 期 " + _pc(sp_r * 180, 180)},
            {"k": "最常跨度", "v": " / ".join("%d（%s）" % (int(x), _pc(csp[x] * T, T)) for x in top_span), "h": "all"},
        ]},
        {"t": "形态", "d": "豹子 / 组三 / 组六", "items": [
            {"k": "组六", "v": _pc(f_all[2] * T, T), "h": "近 180 期 " + _pc(f_r[2] * 180, 180)},
            {"k": "组三", "v": _pc(f_all[1] * T, T), "h": "近 180 期 " + _pc(f_r[1] * 180, 180)},
            {"k": "豹子", "v": _pc(f_all[0] * T, T), "h": "近 180 期 " + _pc(f_r[0] * 180, 180)},
            {"k": "组三平均间隔", "v": "%.1f 期" % gap3, "h": "最长连开 %d 期" % max_run3},
        ]},
        {"t": "大小 / 单双", "d": "≥5 为大，奇数为单", "items": [
            {"k": "3 大", "v": _pc(big_dist[3] * T, T), "h": "2 大 1 小 " + _pc(big_dist[2] * T, T)},
            {"k": "1 大 2 小", "v": _pc(big_dist[1] * T, T), "h": "3 小 " + _pc(big_dist[0] * T, T)},
            {"k": "3 单", "v": _pc(odd_dist[3] * T, T), "h": "2 单 1 双 " + _pc(odd_dist[2] * T, T)},
            {"k": "3 双", "v": _pc(odd_dist[0] * T, T), "h": "1 单 2 双 " + _pc(odd_dist[1] * T, T)},
        ]},
        {"t": "位置冷热", "d": "近 30 期各位出现次数 · 并列取小号", "items":
            [{"k": b["name"],
              "v": "热 " + " ".join("%d(%d次)" % (h[0], h[1]) for h in b["hot"]),
              "h": "冷 " + " ".join("%d(遗漏%d期)" % (g[0], g[1]) for g in b["gap"])}
             for b in pos_blocks]},
        {"t": "重号 / 连号", "d": "与上一期重复的数字、相邻数字", "items": [
            {"k": "0 个重号", "v": _pc(redo_dist[0] * len(redo), len(redo)), "h": "近 180 期 " + _pc(float(np.sum(np.array(redo[-180:]) == 0)), len(redo[-180:]))},
            {"k": "1 个重号", "v": _pc(redo_dist[1] * len(redo), len(redo)), "h": "2 个 " + _pc(redo_dist[2] * len(redo), len(redo))},
            {"k": "含连号", "v": _pc(pair_pc * T, T), "h": "三位里至少一对相邻数字"},
        ]},
        {"t": "和值尾", "d": "和值个位 0–9 的分布", "items": [
            {"k": "最常尾", "v": " / ".join("%d（%s）" % (int(x), _pc(tw[x] * T, T)) for x in np.argsort(tw)[-3:][::-1]), "h": "all"},
        ]},
    ]

    discipline = [
        {"k": "只打 1–2 注", "v": "本期精选固定 2 注", "h": "1000 注压成 2 注，是这台机器唯一的价值来源"},
        {"k": "不追号、不倍投", "v": "连挂不加注", "h": "追号只会放大亏损，不改变中奖概率"},
        {"k": "连挂 3 期停手", "v": "熔断红条", "h": "连续 3 期未中自动亮红，今天忽略需手动点"},
        {"k": "出盘即锁号", "v": "19:00 后不再改", "h": "同一期号码存档不变，改号不会发生"},
        {"k": "复盘只读存档", "v": "不事后改口", "h": "复盘比对的是出盘那一刻的号，不是重算的号"},
        {"k": "停售前 10 分钟不补", "v": "3D 20:20 / 排列三 20:50 截止", "h": "临场改号 9 成是情绪，不是判断"},
        {"k": "每期预算上限", "v": "默认 20 元/期 · 300 元/月", "h": "可在设置页改，超限先停手"},
        {"k": "认清随机", "v": "无 alpha", "h": "200 期回测直选 0–1 次 vs 随机期望 0.4；本库是描述，不是预测"},
    ]

    return {
        "sample": int(T),
        "range": "%s ~ %s" % (dr.issue[0], dr.issue[-1]),
        "blocks": blocks,
        "discipline": discipline,
        "verdict": "所有比例都是历史描述，样本 %d 期；不构成下期概率。" % T,
    }
