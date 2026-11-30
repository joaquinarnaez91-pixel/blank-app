"""Idea 3: calendar / event effects in the DAY session (open -> close) of 3x funds.

Long-only baskets, bought at the 9:30 open and sold at the close (same day):
  bull = equal weight of UPRO, TQQQ, TNA, SOXL, FAS (those trading that day)
  bear = equal weight of SPXU, SQQQ, TZA, SOXS
Flags (known before the open): weekday, turn of month (last day + first 3), pre-holiday, post-holiday,
monthly opex day, day after opex, jobs-report day, FOMC statement day, CPI day (2018-25 only).
Direction (bull or bear basket) is chosen on the in-sample period 2010-2017; judged out of sample 2018-2026.
A pre-2010 check uses 3 x the underlying ETFs' open->close (SPY 1993-, QQQ 1999-, IWM/SMH/XLF 2000-), never
used for selection. Cost 10 bp round trip (5 bp per side).
"""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "tools/research"); sys.path.insert(0, "tools/research/overnight"); sys.path.insert(0, "tools/research/daytime3")
from bars import frame
from calendar_flags import flags
from dt3common import evaluate, line, ETF_RT, OUT

BULL = ["UPRO", "TQQQ", "TNA", "SOXL", "FAS"]
BEAR = ["SPXU", "SQQQ", "TZA", "SOXS"]
UND = ["SPY", "QQQ", "IWM", "SMH", "XLF"]
FLAGS = ["mon", "tue", "wed", "thu", "fri", "tom", "pre_holiday", "holiday_night", "opex_morning", "post_opex",
         "jobs", "fomc_day", "cpi"]
LAST = "2026-11-27"


def oc(sym):
    f = frame(sym, "1d")
    s = pd.Series(f.c.values / f.o.values - 1, index=pd.to_datetime(f.date.values))
    return s[(s.index <= LAST)]


def basket(syms, mult=1.0):
    df = pd.concat({s: oc(s) * mult for s in syms}, axis=1)
    df = df.where(df.abs() < 0.6)                     # drop broken bars
    return df.mean(axis=1, skipna=True)


if __name__ == "__main__":
    spy = frame("SPY", "1d")
    idx = pd.DatetimeIndex(pd.to_datetime(spy.date.values))
    idx = idx[idx <= LAST]
    F = flags(idx)
    bull, bear = basket(BULL), basket(BEAR)
    und3 = basket(UND, 3.0)
    fund_days = bull.dropna().index[bull.dropna().index >= "2010-03-15"]
    split = pd.Timestamp("2018-01-01")
    res = {}
    rows = []
    # first pass: direction choice and IS Sharpes for all 2*13 variants (for the DSR variance)
    srs = []
    tmp = {}
    for fl in FLAGS:
        days = F.index[F[fl]]
        for side, b in (("bull", bull), ("bear", bear)):
            r = (b.reindex(days).dropna() - ETF_RT)
            r = r[r.index >= "2010-03-15"]
            e = evaluate(r, split, 1, 1e-6)
            tmp[(fl, side)] = r
            srs.append(e["is"]["sr"])
    sr_var = float(np.nanvar(srs))
    n_trials = 2 * len(FLAGS) + 2
    for fl in FLAGS:
        gross_is = (bull.reindex(F.index[F[fl]]).dropna())
        gross_is = gross_is[(gross_is.index >= "2010-03-15") & (gross_is.index < split)].mean()
        side = "bull" if gross_is > 0 else "bear"
        r = tmp[(fl, side)]
        e = evaluate(r, split, n_trials, sr_var)
        pre = und3.reindex(F.index[F[fl]]).dropna()
        pre = pre[pre.index < "2010-01-01"] * (1 if side == "bull" else -1) - ETF_RT
        e["pre2010"] = {"n": len(pre), "mean_bp": 1e4 * pre.mean(), "t": float(pre.mean() / pre.std() * np.sqrt(len(pre)))}
        e["side"] = side
        res[fl] = e
        print(line(f"{fl} -> {side}", e), f"| pre-2010 {e['pre2010']['mean_bp']:+.1f}bp t {e['pre2010']['t']:+.2f}")
    # controls: every day
    for side, b in (("bull", bull), ("bear", bear)):
        r = b.reindex(fund_days).dropna() - ETF_RT
        e = evaluate(r, split, n_trials, sr_var)
        res["all_" + side] = e
        print(line(f"ALL DAYS {side}", e))
    json.dump({"n_trials": n_trials, "sr_var": sr_var, "res": res}, open(OUT / "calendar_intraday.json", "w"), default=float, indent=1)
