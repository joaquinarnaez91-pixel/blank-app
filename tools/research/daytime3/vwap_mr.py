"""Idea 2: VWAP-deviation mean reversion in the most liquid large caps (long only).

5-minute version (65 sessions, top-100 large caps as of 2026-08-25):
  session VWAP from typical price (h+l+c)/3; band sigma = volume-weighted std of typical price around VWAP.
  Signal at the close of any bar from 10:30 on (last signal bar 15:20): z = (close - VWAP) / sigma <= -k.
  Buy at the next bar's open. Exit: a limit sell at the VWAP level known at entry (filled when a later bar's
  high reaches it, at max(limit, bar open)), else at the 16:00 close; or simply hold to the close.
  One entry per stock per day; the day's portfolio = the first 3 signals (then most negative z), equal weight.
Hourly version (vwap_hourly.py; 730 sessions, Jan 2024-Nov 2026; point-in-time top-100 by 60-day dollar volume each day):
  hourly VWAP; signal at the close of the 10:30, 11:30, 12:30, 13:30 bars; sigma = std of the same-bar
  VWAP deviation over the stock's previous 20 sessions (point in time). Same entry/exit/portfolio rules.
Costs 20 bp round trip. In-sample = first 2/3 of the sessions, out of sample = last 1/3.
"""
import sys, json, itertools
import numpy as np, pandas as pd
sys.path.insert(0, "tools/research"); sys.path.insert(0, "tools/research/daytime3")
from m5 import m5, col
from dt3common import evaluate, line, STK_RT, OUT

K_TOP = 3


def exits(X, jb, entry_px, limit):
    """from bar jb (entry bar, bought at its open) to the close; returns (vwap-exit return, close return)."""
    h, o = X["h"], X["o"]
    rc = X["c"][-1] / entry_px - 1
    hit = np.where(h[jb:] >= limit)[0]
    if len(hit):
        b = jb + hit[0]
        px = max(limit, o[b]) if b > jb else limit
        return px / entry_px - 1, rc
    return rc, rc


def trades_5m(names, k):
    rows = []
    j0 = col(630); jl = col(920)
    for n in names:
        r = m5(n)
        if r is None:
            continue
        dn, X = r
        tp = (X["h"] + X["l"] + X["c"]) / 3
        v = np.nan_to_num(X["v"])
        cv = np.cumsum(v, axis=1)
        vw = np.cumsum(tp * v, axis=1) / np.where(cv > 0, cv, np.nan)
        var = np.cumsum(v * tp * tp, axis=1) / np.where(cv > 0, cv, np.nan) - vw ** 2
        sig = np.sqrt(np.clip(var, 0, None))
        z = (X["c"] - vw) / np.where(sig > 0, sig, np.nan)
        for i in range(len(dn)):
            zz = z[i, j0:jl + 1]
            hit = np.where(zz <= -k)[0]
            if not len(hit):
                continue
            j = j0 + hit[0]
            row = {f: X[f][i] for f in X}
            ep = row["o"][j + 1]
            if not ep > 0:
                continue
            rv, rc = exits(row, j + 1, ep, vw[i, j])
            rows.append((dn[i], n, j, z[i, j], rv, rc))
    return pd.DataFrame(rows, columns=["d", "n", "j", "z", "r_vwap", "r_close"])


def portfolio(T, col_):
    if T.empty:
        return pd.Series(dtype=float)
    T = T.sort_values(["d", "j", "z"])
    return T.groupby("d").head(K_TOP).groupby("d")[col_].mean() - STK_RT


def run_5m():
    names = json.load(open("trader/data/daytime3/largecaps.json"))["largecaps"]
    out = {}
    for k in (2.0, 2.5, 3.0):
        T = trades_5m(names, k)
        out[k] = T
    return out


if __name__ == "__main__":
    out = run_5m()
    dates = sorted(set(pd.concat([t.d for t in out.values()])))
    variants = {}
    for k, T in out.items():
        for ex in ("r_vwap", "r_close"):
            variants[f"5m VWAP z<=-{k} exit {ex[2:]}"] = portfolio(T, ex)
        print(k, "trades", len(T), "days", T.d.nunique(), "mean trade gross vwap/close bp",
              round(1e4 * T.r_vwap.mean(), 1), round(1e4 * T.r_close.mean(), 1), "vwap fill rate",
              round(float((T.r_vwap != T.r_close).mean()), 2))
    allD = pd.to_datetime(sorted(set().union(*[set(t.d) for t in out.values()])))
    split = pd.Timestamp("2026-10-27")
    srs = [evaluate(v, split, 1, 1e-6)["is"]["sr"] for v in variants.values()]
    pickle_out = {k: v for k, v in variants.items()}
    pd.to_pickle(pickle_out, OUT / "vwap_5m_series.pkl")
    json.dump({"srs": srs}, open(OUT / "vwap_5m_srs.json", "w"), default=float)
    for k, v in variants.items():
        print(line(k, evaluate(v, split, len(variants), float(np.nanvar(srs)))))
