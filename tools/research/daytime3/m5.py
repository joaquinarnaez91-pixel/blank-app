"""5-minute session matrices: full sessions only (78 bars 9:30..15:55), dates <= LAST."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "tools/research")
from bars import frame
LAST = "2026-11-27"
TODS = list(range(570, 960, 5))


def m5(sym):
    df = frame(sym, "5m")
    if df is None:
        return None
    df = df[df.date <= pd.Timestamp(LAST).date()]
    cnt = df.groupby("date").size()
    df = df[df.date.isin(cnt[cnt == 78].index)]
    out = {}
    for f in ("o", "h", "l", "c", "v"):
        out[f] = df.pivot_table(index="date", columns="tod", values=f).reindex(columns=TODS)
    dates = pd.to_datetime(out["o"].index)
    return dates, {f: out[f].to_numpy(float) for f in out}


def col(tod):
    return TODS.index(tod)
