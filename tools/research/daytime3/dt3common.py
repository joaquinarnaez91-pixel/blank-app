"""Shared evaluation for daytime round 3 (agent-daytime3).

Costs (owner's instruction for this round, stricter than STANDARDS.md): 5 bp per side for ETFs and 3x funds
(10 bp round trip), 10 bp per side for stocks (20 bp round trip). Every strategy is flat overnight.
All t-stats are on the DAILY strategy series (flat days = 0 when stated, else active days only).
"""
import sys, math, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "tools/research")
from stats import summary, deflated_sharpe

ETF_RT = 0.0010
STK_RT = 0.0020
OUT = Path("trader/data/daytime3"); OUT.mkdir(parents=True, exist_ok=True)
AUTHOR = "agent-daytime3"


def tstat(x):
    x = pd.Series(x).dropna()
    if len(x) < 3 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / x.std(ddof=1) * math.sqrt(len(x)))


def stats_block(r):
    """r: daily series of active-day returns (net). Returns mean bp, t, Sharpe (annualised on active days
    scaled by sqrt(active days per year)), n."""
    r = pd.Series(r).dropna()
    n = len(r)
    if n < 3:
        return {"n": n, "mean_bp": float("nan"), "t": float("nan"), "sr": float("nan")}
    yrs = max((pd.Timestamp(r.index[-1]) - pd.Timestamp(r.index[0])).days / 365.25, 1 / 252)
    per_year = min(252.0, n / yrs)
    sd = r.std(ddof=1)
    return {"n": n, "mean_bp": 1e4 * r.mean(), "t": tstat(r),
            "sr": r.mean() / sd * math.sqrt(per_year) if sd > 0 else float("nan"), "per_year": per_year,
            "hit": float((r > 0).mean())}


def evaluate(r, split, n_trials, sr_var):
    """In-sample (< split) / out-of-sample (>= split) numbers plus halves of the in-sample period and
    the deflated Sharpe of the in-sample series given the family trial count."""
    r = pd.Series(r).dropna()
    r.index = pd.to_datetime(r.index)
    ins, oos = r[r.index < split], r[r.index >= split]
    m = len(ins) // 2
    A = stats_block(ins); B = stats_block(oos)
    h1, h2 = stats_block(ins.iloc[:m]), stats_block(ins.iloc[m:])
    dsr = float("nan")
    if A["n"] > 10 and not math.isnan(A["sr"]):
        z = ins
        dsr, _ = deflated_sharpe(A["sr"], A["n"], max(n_trials, 1), max(sr_var, 1e-6), skew=float(z.skew()),
                                 kurt=float(z.kurt() + 3), per_year=A["per_year"])
    return {"is": A, "oos": B, "is_h1": h1, "is_h2": h2, "dsr": dsr}


def line(name, e):
    a, b = e["is"], e["oos"]
    return (f"{name:<48} IS n {a['n']:4d} {a['mean_bp']:+7.1f}bp t {a['t']:+5.2f} SR {a['sr']:+5.2f} | "
            f"halves t {e['is_h1']['t']:+5.2f}/{e['is_h2']['t']:+5.2f} | OOS n {b['n']:4d} {b['mean_bp']:+7.1f}bp "
            f"t {b['t']:+5.2f} | DSR {e['dsr']:.2f}")


def family_trials(family, extra=0):
    from registry import trials
    return trials(family) + extra
