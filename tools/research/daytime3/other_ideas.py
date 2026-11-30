"""Idea 4: literature families not yet in the registry (all long only, flat overnight).

(a) Day-session return persistence / seasonality, daily panel 2017-2026, point-in-time top-500 stocks:
    buy at the open the 10 stocks with the highest mean open->close return over
      - the previous 20 or 60 sessions (intraday persistence; Lou-Polk-Skouras 2019 report intraday-return
        persistence in the cross-section), or
      - the same weekday over the previous 8 or 20 weeks (lags 5, 10, ...; Heston-Korajczyk-Sadka 2010,
        Keloharju-Linnainmaa-Nyberg 2016 return seasonalities),
    sell at the close. 20 bp round trip. In-sample 2017-2022, out of sample 2023-2026.
(b) Same-slot intraday seasonality on hourly bars (Heston-Korajczyk-Sadka 2010: a stock's return in a given
    half-hour predicts its return in the same half-hour on following days, strongest at the open and close):
    point-in-time top-200; buy the 10 names with the highest mean same-slot return over the previous 20
    sessions, hold only that slot: first hour (9:30->10:30) or last half hour (15:30->16:00). 20 bp round trip.
(c) Pre-FOMC morning drift (Lucca & Moench 2015) inside the day session: buy UPRO+TQQQ at the 9:30 open of
    an FOMC statement day, sell at 13:30 (before the 14:00 statement). Hourly bars 2024-2026 only (few events);
    the daily open->close FOMC-day test is in calendar_intraday.py. 10 bp round trip.
"""
import sys, json, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "tools/research")


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent)); spec.loader.exec_module(m); sys.path.pop(0)
    return m


ih = load_mod("ih_common", "tools/research/intraday_hourly/common.py")
xs = load_mod("xs_common", "tools/research/xsec_swing/common.py")
dt3 = load_mod("dt3common", "tools/research/daytime3/dt3common.py")
cal = load_mod("calendar_flags", "tools/research/overnight/calendar_flags.py")
LAST = pd.Timestamp("2026-11-27")
RES = {}


def part_a(D):
    U = D.universe(k=500)
    R = D.RID.copy()
    R[np.abs(R) > 0.5] = np.nan
    sig = {}
    df = pd.DataFrame(R)
    sig["persist L20"] = df.rolling(20, min_periods=15).mean().shift(1).values
    sig["persist L60"] = df.rolling(60, min_periods=45).mean().shift(1).values
    for w in (8, 20):
        acc = np.zeros_like(R); cnt = np.zeros_like(R)
        for k in range(1, w + 1):
            x = xs.shift(R, 5 * k)
            acc += np.nan_to_num(x); cnt += ~np.isnan(x)
        s = acc / np.where(cnt >= 0.75 * w, cnt, np.nan)
        sig[f"weekday seasonality {w}w"] = s
    out = {}
    dates = pd.to_datetime(D.dates)
    for name, S in sig.items():
        S = np.where(U, S, np.nan)
        rk = pd.DataFrame(S).rank(axis=1, ascending=False, method="first").values
        sel = (rk <= 10) & ~np.isnan(R)
        ret = np.where(sel, R, np.nan)
        r = pd.Series(np.nanmean(ret, axis=1), index=dates)
        r = r[(r.index >= "2017-03-01") & (r.index <= LAST)].dropna() - dt3.STK_RT
        out["(a) " + name + " top10"] = r
    return out, pd.Timestamp("2023-01-01")


def part_b(D):
    U = D.universe(k=200)
    dates = pd.to_datetime(D.dates)
    t0 = int(np.searchsorted(D.dates, "2023-12-01"))
    have = {p.stem for p in Path("trader/data/1h").glob("*.npz")}
    cand = sorted({str(D.syms[j]) for j in np.where(U[t0:].any(axis=0))[0]} & have)
    slots = {"first hour": None, "last half hour": None}
    rows = []
    for s in cand:
        r = ih.hourly_pivot(s)
        if r is None:
            continue
        dd, X = r
        dd = pd.to_datetime(dd)
        o, c = X["o"], X["c"]
        r1 = c[:, 0] / o[:, 0] - 1
        r7 = c[:, 6] / o[:, 6] - 1
        f1 = pd.Series(r1).rolling(20, min_periods=15).mean().shift(1).values
        f7 = pd.Series(r7).rolling(20, min_periods=15).mean().shift(1).values
        j = D.col[s]
        inu = pd.Series(U[:, j], index=dates).reindex(dd).fillna(False).values
        rows.append(pd.DataFrame({"d": dd, "n": s, "u": inu, "r1": r1, "r7": r7, "f1": f1, "f7": f7}))
    T = pd.concat(rows)
    T = T[T.u & (T.d <= LAST)]
    out = {}
    for lab, f, r in (("first hour", "f1", "r1"), ("last half hour", "f7", "r7")):
        X = T.dropna(subset=[f, r]).sort_values(f, ascending=False)
        top = X.groupby("d").head(10).groupby("d")[r].mean()
        allm = X.groupby("d")[r].mean()
        print(f"(b) {lab}: top10 gross {1e4*top.mean():+.1f}bp vs universe {1e4*allm.mean():+.1f}bp, "
              f"spread t {dt3.tstat(top - allm):+.2f}")
        out[f"(b) same-slot seasonality {lab} top10"] = top - dt3.STK_RT
    alld = sorted(T.d.unique())
    return out, pd.Timestamp(alld[int(len(alld) * 2 / 3)])


def part_c():
    fomc = set(pd.Timestamp(x) for x in cal.FOMC.split())
    legs = []
    for f in ("UPRO", "TQQQ"):
        dd, X = ih.hourly_pivot(f)
        dd = pd.to_datetime(dd)
        r = pd.Series(X["o"][:, 4] / X["o"][:, 0] - 1, index=dd)       # 9:30 open -> 13:30 bar open
        legs.append(r)
    r = pd.concat(legs, axis=1).mean(axis=1)
    ev = r[r.index.isin(fomc)] - dt3.ETF_RT
    other = r[~r.index.isin(fomc)] - dt3.ETF_RT
    print(f"(c) pre-FOMC 9:30->13:30 UPRO/TQQQ: n {len(ev)} mean {1e4*ev.mean():+.1f}bp t {dt3.tstat(ev):+.2f}; "
          f"other days {1e4*other.mean():+.1f}bp")
    return {"(c) pre-FOMC morning 9:30->13:30 3x": ev}, pd.Timestamp("2025-07-01")


if __name__ == "__main__":
    D = xs.Data()
    groups = [part_a(D), part_b(D), part_c()]
    allv = {}
    splits = {}
    for v, sp in groups:
        for k, s in v.items():
            allv[k] = s; splits[k] = sp
    srs = [dt3.evaluate(s, splits[k], 1, 1e-6)["is"]["sr"] for k, s in allv.items()]
    nt = len(allv); srv = float(np.nanvar(srs))
    for k, s in allv.items():
        e = dt3.evaluate(s, splits[k], nt, srv)
        e["gross_bp"] = 1e4 * (s.mean() + (dt3.ETF_RT if k.startswith("(c)") else dt3.STK_RT))
        e["split"] = str(splits[k].date())
        RES[k] = e
        print(dt3.line(k, e), f"| gross {e['gross_bp']:+.1f}bp split {e['split']}")
    json.dump({"n_trials": nt, "res": RES}, open(dt3.OUT / "other_ideas.json", "w"), default=float, indent=1)
