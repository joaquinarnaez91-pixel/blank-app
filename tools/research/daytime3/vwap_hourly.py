"""Idea 2, long sample: hourly VWAP-deviation mean reversion, point-in-time top-100 large caps, Jan 2024-Nov 2026.

Signal at the close of the 10:30, 11:30, 12:30 and 13:30 hourly bars: dev = close / VWAP(typical price, from
9:30) - 1; sigma = std of the stock's same-bar dev over its previous 20 sessions (point in time); z = dev/sigma.
Buy at the next bar's open when z <= -k (first signal per stock per day). Exit: limit sell at the VWAP level
known at entry (filled when a later bar's high reaches it, at max(limit, open)), else the 16:00 close; or hold to
the close. Day portfolio: first 3 signals (earliest bar, then most negative z), equal weight. 20 bp round trip.
Universe each day: top 100 common stocks by 60-day dollar volume through the prior day, price >= $5 (xsec_swing
panel), with hourly bars cached. In-sample = first 2/3 of the sessions, out of sample = last 1/3.
"""
import sys, json, importlib.util
import numpy as np, pandas as pd
sys.path.insert(0, "tools/research")


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(__import__("pathlib").Path(path).parent))
    spec.loader.exec_module(m)
    sys.path.pop(0)
    return m


ih = load_mod("ih_common", "tools/research/intraday_hourly/common.py")
xs = load_mod("xs_common", "tools/research/xsec_swing/common.py")
dt3 = load_mod("dt3common", "tools/research/daytime3/dt3common.py")
LAST = pd.Timestamp("2026-11-27")


def stock_trades(sym, ok_dates, ks):
    r = ih.hourly_pivot(sym)
    if r is None:
        return []
    dates, X = r
    dates = pd.to_datetime(dates)
    o, h, l, c, v = (X[f] for f in "ohlcv")
    tp = (h + l + c) / 3
    v = np.nan_to_num(v)
    cv = np.cumsum(v, axis=1)
    vw = np.cumsum(tp * v, axis=1) / np.where(cv > 0, cv, np.nan)
    dev = c / vw - 1
    sig = pd.DataFrame(dev).rolling(20, min_periods=15).std().shift(1).values
    z = dev / sig
    out = []
    for i, d in enumerate(dates):
        if d > LAST or d not in ok_dates:
            continue
        for k in ks:
            for b in (1, 2, 3, 4):
                if z[i, b] <= -k:
                    ep = o[i, b + 1]; lim = vw[i, b]
                    rc = c[i, 6] / ep - 1
                    rv = rc
                    for bb in range(b + 1, 7):
                        if h[i, bb] >= lim:
                            px = max(lim, o[i, bb]) if bb > b + 1 else lim
                            rv = px / ep - 1
                            break
                    out.append((d, sym, k, b, z[i, b], rv, rc))
                    break
    return out


if __name__ == "__main__":
    D = xs.Data()
    U = D.universe(k=100)
    have = {p.stem for p in __import__("pathlib").Path("trader/data/1h").glob("*.npz")}
    rows = []
    t0 = int(np.searchsorted(D.dates, "2024-01-01"))
    cand = sorted({str(D.syms[j]) for j in np.where(U[t0:].any(axis=0))[0]} & have)
    print("candidate names", len(cand))
    for s in cand:
        j = D.col[s]
        ok = set(pd.to_datetime(D.dates[t0:][U[t0:, j]]))
        rows += stock_trades(s, ok, (2.0, 3.0))
    T = pd.DataFrame(rows, columns=["d", "n", "k", "b", "z", "r_vwap", "r_close"])
    T.to_pickle(dt3.OUT / "vwap_hourly_trades.pkl")
    variants = {}
    for k in (2.0, 3.0):
        Tk = T[T.k == k].sort_values(["d", "b", "z"])
        P = Tk.groupby("d").head(3)
        print(k, "trades", len(Tk), "days", Tk.d.nunique(), "gross trade bp vwap/close", round(1e4 * Tk.r_vwap.mean(), 1),
              round(1e4 * Tk.r_close.mean(), 1), "t(all-trades daily mean, close)", round(dt3.tstat(Tk.groupby("d").r_close.mean()), 2))
        for ex in ("r_vwap", "r_close"):
            variants[f"1h VWAP z<=-{k:g} exit {ex[2:]}"] = P.groupby("d")[ex].mean() - dt3.STK_RT
    alld = sorted(T.d.unique())
    split = pd.Timestamp(alld[int(len(alld) * 2 / 3)])
    srs = [dt3.evaluate(v, split, 1, 1e-6)["is"]["sr"] for v in variants.values()]
    prev = json.load(open(dt3.OUT / "vwap_5m_srs.json"))["srs"]
    nt = len(variants) + len(prev)
    srv = float(np.nanvar(srs + prev))
    res = {}
    for k, v in variants.items():
        e = dt3.evaluate(v, split, nt, srv); res[k] = e
        print(dt3.line(k, e))
    print("split", split.date(), "trials", nt)
    json.dump({"split": str(split.date()), "n_trials": nt, "res": res}, open(dt3.OUT / "vwap_hourly.json", "w"), default=float, indent=1)
