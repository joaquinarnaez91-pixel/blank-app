"""Idea 1: closing / last-10-minute momentum (enter 15:45 or 15:50 at the bar open, exit at the 16:00 close).

(a) 3x-fund pairs: the day-so-far of the underlying (SPY->UPRO/SPXU, QQQ->TQQQ/SQQQ, IWM->TNA/TZA,
    SMH->SOXL/SOXS, XLF->FAS) at the entry time picks the fund: momentum buys the fund in the day's direction,
    reversal buys the other one. Filters: |day-so-far| >= theta (0, 1%), optional relative volume of the
    underlying (cumulative volume to entry / mean of the prior 10 sessions at the same time) >= 1.2.
    Leveraged-ETF rebalancing (Cheng & Madhavan 2009) predicts momentum on large-move days.
(b) Top-100 large caps (point in time as of 2026-08-25): buy the 5 strongest (momentum) or 5 weakest
    (reversal) day-so-far names with relative volume >= 1.5 at the entry time.
Daily portfolio series (equal weight across positions), costs 10 bp RT funds / 20 bp RT stocks.
In-sample = first 2/3 of the sessions, out of sample = last 1/3.
"""
import sys, json, itertools
import numpy as np, pandas as pd
sys.path.insert(0, "tools/research"); sys.path.insert(0, "tools/research/daytime3")
from m5 import m5, col
from dt3common import evaluate, line, ETF_RT, STK_RT, OUT

PAIRS = [("SPY", "UPRO", "SPXU"), ("QQQ", "TQQQ", "SQQQ"), ("IWM", "TNA", "TZA"), ("SMH", "SOXL", "SOXS"), ("XLF", "FAS", None)]


def rv(v, j, n=10):
    cum = np.nancumsum(v, axis=1)[:, j - 1]          # volume of bars before the entry bar
    base = pd.Series(cum).rolling(n, min_periods=5).mean().shift(1).values
    return cum / base


def run():
    data = {}
    for u, b, s in PAIRS:
        for x in (u, b, s):
            if x and x not in data:
                data[x] = m5(x)
    dates = data["SPY"][0]
    split = dates[int(len(dates) * 2 / 3)]
    variants = {}
    for entry, theta, volf, mode in itertools.product((945, 950), (0.0, 0.01), (False, True), ("mom", "rev")):
        j = col(entry)
        per = []
        for u, b, s in PAIRS:
            du, U = data[u]
            o0 = U["o"][:, 0]; pe = U["o"][:, j]
            dsf = pe / o0 - 1
            r_rel = rv(U["v"], j)
            ser = {}
            for fund in (b, s):
                if fund is None:
                    continue
                df_, Fd = data[fund]
                ret = pd.Series(Fd["c"][:, -1] / Fd["o"][:, j] - 1, index=df_)
                ser[fund] = ret.reindex(du).values
            up = dsf > 0
            pick_bull = up if mode == "mom" else ~up
            r = np.where(pick_bull, ser[b], ser[s] if s else np.nan)
            ok = (np.abs(dsf) >= theta)
            if volf:
                ok &= r_rel >= 1.2
            r = np.where(ok, r - ETF_RT, np.nan)
            per.append(pd.Series(r, index=du))
        P = pd.concat(per, axis=1).mean(axis=1, skipna=True).dropna()
        variants[f"funds {mode} {entry//60}:{entry%60:02d} th{theta:.0%} rv{int(volf)}"] = P
    # (b) large caps
    names = json.load(open("trader/data/daytime3/largecaps.json"))["largecaps"]
    L = {n: m5(n) for n in names}
    L = {n: v for n, v in L.items() if v is not None}
    for entry, mode in itertools.product((945, 950), ("mom", "rev")):
        j = col(entry)
        frames = []
        for n, (dn, X) in L.items():
            dsf = X["o"][:, j] / X["o"][:, 0] - 1
            frames.append(pd.DataFrame({"d": dn, "n": n, "dsf": dsf, "rv": rv(X["v"], j),
                                        "ret": X["c"][:, -1] / X["o"][:, j] - 1}))
        D = pd.concat(frames).dropna()
        D = D[D.rv >= 1.5]
        D = D.sort_values("dsf", ascending=(mode == "rev"))
        P = D.groupby("d").head(5).groupby("d").ret.mean() - STK_RT
        variants[f"stocks {mode} {entry//60}:{entry%60:02d} top5 rv1.5"] = P
    gross = {}
    srs = [evaluate(v, split, 1, 1e-6)["is"]["sr"] for v in variants.values()]
    sr_var = float(np.nanvar(srs)); nt = len(variants)
    res = {}
    for k, v in variants.items():
        e = evaluate(v, split, nt, sr_var)
        e["gross_bp_all"] = 1e4 * (v.mean() + (ETF_RT if k.startswith("funds") else STK_RT))
        res[k] = e
        print(line(k, e), f"| gross {e['gross_bp_all']:+.1f}bp")
    print("sessions", len(dates), dates[0].date(), dates[-1].date(), "split", split.date(), "variants", nt)
    json.dump({"n_trials": nt, "sr_var": sr_var, "split": str(split.date()), "sessions": len(dates), "res": res},
              open(OUT / "close_momo.json", "w"), default=float, indent=1)


if __name__ == "__main__":
    run()
