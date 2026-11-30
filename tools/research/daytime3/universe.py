"""Point-in-time large-cap list for the daytime round-3 studies.

Top 100 common stocks by mean dollar volume over the 60 sessions ending 2026-08-25 (the day before the
5-minute cache begins), actual price >= $5, from the 10-year daily panel. Written to
trader/data/daytime3/largecaps.json. Known look-ahead: the panel only holds names listed today.
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "tools/research"); sys.path.insert(0, "tools/research/xsec_swing")
from common import Data

FUNDS = ["TQQQ", "SOXL", "UPRO", "TNA", "FAS", "SQQQ", "SOXS", "SPXU", "TZA"]
ETFS = ["SPY", "QQQ", "IWM", "SMH", "XLF"]
OUT = Path("trader/data/daytime3"); OUT.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    d = Data()
    t = int(np.searchsorted(d.dates, "2026-08-26"))       # ADV through t-1
    r = d.adv_rank[t]
    idx = np.where(r <= 100)[0]
    names = [str(d.syms[j]) for j in idx[np.argsort(r[idx])]]
    json.dump({"asof": str(d.dates[t - 1]), "largecaps": names, "funds": FUNDS, "etfs": ETFS}, open(OUT / "largecaps.json", "w"))
    print(len(names), names[:20])
