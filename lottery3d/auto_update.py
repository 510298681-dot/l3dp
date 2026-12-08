#!/usr/bin/env python3
"""Actions 用：先尝试抓最新开奖，抓不到就沿用仓库里的旧数据，不让整条流程失败。"""
import traceback, sys

try:
    import refresh
    print(refresh.rebuild(True))
except Exception:
    traceback.print_exc()
    print("抓取失败，沿用上次数据继续")
sys.exit(0)
