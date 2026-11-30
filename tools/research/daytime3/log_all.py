"""Append the round-3 daytime experiments to tools/research/registry.jsonl (run once)."""
import sys, json
sys.path.insert(0, "tools/research")
from registry import log
O = "trader/data/daytime3/"
A = "agent-daytime3"
C = "tools/research/daytime3/"
r2 = lambda x: None if x != x else round(float(x), 2)

cal = json.load(open(O + "calendar_intraday.json"))["res"]
best = max((k for k in cal if not k.startswith("all")), key=lambda k: cal[k]["is"]["t"] if cal[k]["is"]["t"] == cal[k]["is"]["t"] else -9)
m = {"best_IS": best, "best_IS_bp": r2(cal[best]["is"]["mean_bp"]), "best_IS_t": r2(cal[best]["is"]["t"]),
     "best_OOS_bp": r2(cal[best]["oos"]["mean_bp"]), "best_OOS_t": r2(cal[best]["oos"]["t"]), "best_DSR": r2(cal[best]["dsr"]),
     "max_IS_t_any_flag": r2(max(v["is"]["t"] for k, v in cal.items() if v["is"]["t"] == v["is"]["t"])),
     "all_days_bull_bp": r2(cal["all_bull"]["is"]["mean_bp"]), "all_days_bear_bp": r2(cal["all_bear"]["is"]["mean_bp"])}
log("calendar_intraday", "Calendar/event day-session effects on 3x funds (weekday, TOM, holidays, opex, jobs, FOMC, CPI), open->close",
    "Calendar anomalies (turn of month, pre-holiday, weekday, event days) show up in the day session of 3x funds",
    "Yahoo 1d 3x funds 2010-03..2026-11-27 (bear funds from 2009-10); pre-2010 check 3x SPY/QQQ/IWM/SMH/XLF O->C; event dates approximate (calendar_flags.py)",
    "bull basket UPRO/TQQQ/TNA/SOXL/FAS or bear basket SPXU/SQQQ/TZA/SOXS bought at the open, sold at the close on flagged days; side chosen in-sample 2010-17, OOS 2018-26; 10 bp RT",
    28, m, "rejected", "No flag reaches t 1 in-sample. Pre-holiday (+20 bp IS, +18 bp OOS, t < 1) and post-opex are the only positive both periods; DSR 0.19. 3x baskets lose intraday on average (bull -7 bp/day, bear -21 bp/day net).",
    C + "calendar_intraday.py", A)

cm = json.load(open(O + "close_momo.json"))
R = cm["res"]
f = lambda k: {"IS_bp": r2(R[k]["is"]["mean_bp"]), "IS_t": r2(R[k]["is"]["t"]), "OOS_bp": r2(R[k]["oos"]["mean_bp"]), "OOS_t": r2(R[k]["oos"]["t"])}
m = {"funds_mom_1550_all": f("funds mom 15:50 th0% rv0"), "funds_mom_1545_all": f("funds mom 15:45 th0% rv0"),
     "funds_rev_1545_big_days": f("funds rev 15:45 th1% rv0"), "stocks_mom_1550": f("stocks mom 15:50 top5 rv1.5"),
     "best_DSR": r2(max((v["dsr"] for v in R.values() if v["dsr"] == v["dsr"]), default=0))}
log("closing_momentum", "Last-10/15-minute momentum into the close (15:45/15:50 -> 16:00), 3x-fund pairs and top-100 large caps",
    "Closing-auction / LETF-rebalancing flows (Cheng & Madhavan 2009) make the day's direction continue in the last minutes, more on large-move, high-volume days",
    f"Yahoo 5m, {cm['sessions']} full sessions 2026-08-26..2026-11-25; top-100 large caps by ADV as of 2026-08-25 (PIT)",
    "funds: underlying day-so-far sign picks bull/bear fund, |dsf|>=0/1%, RV>=1.2 filter; stocks: top/bottom 5 dsf with RV>=1.5; mom and rev; 10/20 bp RT; IS first 2/3, OOS last 1/3",
    cm["n_trials"], m, "rejected",
    "Momentum loses (funds 15:50 -17 bp/day IS t -3.9, gross ~0). Reversal on |dsf|>=1% days +38 bp gross at 15:45 but t 1.4 IS, sign flips at 15:50 OOS; same family as the rejected 15:30 fade. 65 sessions only.",
    C + "close_momo.py", A)

v1 = json.load(open(O + "vwap_hourly.json"))
R = v1["res"]
m = {k.replace(" ", "_"): {"IS_bp": r2(v["is"]["mean_bp"]), "IS_t": r2(v["is"]["t"]), "OOS_bp": r2(v["oos"]["mean_bp"]), "OOS_t": r2(v["oos"]["t"])} for k, v in R.items()}
m["5m_best_IS_t"] = -1.11; m["5m_gross_trade_bp_k2"] = -17.9; m["hourly_gross_trade_bp_k2"] = -0.3; m["best_DSR"] = 0.0
log("vwap_reversion", "VWAP-deviation mean reversion, large caps (5m 65 sessions; hourly 730 sessions PIT top-100)",
    "Liquid large caps k sigma below session VWAP after 10:30 revert toward VWAP by the close",
    "Yahoo 5m 2026-08-26..11-25 (fixed PIT top-100 as of 08-25); Yahoo 1h 2024-01..2026-11-25 with daily PIT top-100 by 60-day $vol (191 names)",
    "5m: intraday vol-weighted band, k 2/2.5/3; 1h: z vs 20-session same-bar std, k 2/3; buy next bar open; exit limit at entry VWAP or close; first 3 signals/day; 20 bp RT; IS 2/3, OOS 1/3",
    v1["n_trials"], m, "rejected",
    "No reversion: 5m trades lose 18-28 bp gross (prices k sigma below VWAP keep falling); hourly trades ~0 gross, so -20 to -27 bp/day net IS (t -2.4 to -4.7).",
    C + "vwap_mr.py, " + C + "vwap_hourly.py", A)

o = json.load(open(O + "other_ideas.json"))["res"]
g = lambda k: {"IS_bp": r2(o[k]["is"]["mean_bp"]), "IS_t": r2(o[k]["is"]["t"]), "OOS_bp": r2(o[k]["oos"]["mean_bp"]),
               "OOS_t": r2(o[k]["oos"]["t"]), "gross_bp": r2(o[k]["gross_bp"]), "DSR": r2(o[k]["dsr"])}
ka = [k for k in o if k.startswith("(a)")]; kb = [k for k in o if k.startswith("(b)")]; kc = [k for k in o if k.startswith("(c)")]
log("intraday_seasonality", "Day-session return persistence and weekday seasonality (daily panel), top-10 long, open->close",
    "Stocks with high past open->close returns (last 20/60 sessions, or same weekday over 8/20 weeks) keep earning them in the day session (Heston-Korajczyk-Sadka 2010; Keloharju-Linnainmaa-Nyberg 2016)",
    "xsec_swing daily panel 2017-03..2026-11-27, PIT top-500 by 60-day $vol, price >= $5 (names listed today: survivorship caveat)",
    "rank at the open on lagged O->C means, buy top 10 at the open, sell at the close; 20 bp RT; IS 2017-22, OOS 2023-26", len(ka),
    {k[4:].replace(" ", "_"): g(k) for k in ka}, "rejected", "Top-10 names earn -4 to -7 bp gross per day: no persistence at the day level in large caps.",
    C + "other_ideas.py", A)
log("intraday_seasonality", "Same-slot intraday seasonality (hourly): first hour and last half hour, top-10 of PIT top-200",
    "A stock's return in a given half-hour/hour predicts the same slot on following days (Heston-Korajczyk-Sadka 2010)",
    "Yahoo 1h 2024-01..2026-11-25, daily PIT top-200 by 60-day $vol", "rank by 20-session mean same-slot return; buy top 10 at the slot open, sell at slot end; 20 bp RT",
    len(kb), {k[4:].replace(" ", "_"): g(k) for k in kb} | {"last_half_hour_spread_vs_universe_bp": 4.2, "last_half_hour_spread_t": 3.23},
    "rejected", "Replicates gross in the last half hour (top 10 +4.3 bp vs universe +0.1 bp, spread t 3.2) but the edge is ~1/5 of a 20 bp round trip. First hour: no effect.",
    C + "other_ideas.py", A)
log("event_intraday", "Pre-FOMC morning drift in the day session: UPRO+TQQQ 9:30 -> 13:30 on FOMC statement days",
    "Lucca & Moench 2015: equities drift up before the 14:00 FOMC statement", "Yahoo 1h 2024-01..2026-11 (23 FOMC days; dates from calendar_flags.py)",
    "buy at the open, sell at 13:30; 10 bp RT; IS before 2025-07, OOS after", len(kc), g(kc[0]), "rejected",
    "-32 bp per event (t -1.8); the drift (if still present) is overnight, already captured by the overnight model. Daily FOMC-day open->close is in calendar_intraday (also negative OOS).",
    C + "other_ideas.py", A)
print("logged")
