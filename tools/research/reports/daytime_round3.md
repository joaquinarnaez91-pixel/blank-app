# Daytime round 3: closing momentum, VWAP reversion, calendar days, intraday seasonality

Agent: agent-daytime3, Nov 30 2026. Code: `tools/research/daytime3/`. Results: `trader/data/daytime3/*.json`.
Registry: 6 new lines (families `calendar_intraday`, `closing_momentum`, `vwap_reversion`,
`intraday_seasonality` x2, `event_intraday`), **65 variants** in total.

**Verdict: nothing is ready for a live trial, not even a pilot.** No variant reaches t > 3 in-sample with a
positive holdout. The best deflated-Sharpe probability in the whole round is 0.19.

## Setup
- Account: $1,000 cash, long only, whole shares, flat by the close.
- Costs, stricter than STANDARDS.md as the owner asked: 5 bp per side for ETFs and 3x funds (10 bp round
  trip), 10 bp per side for stocks (20 bp round trip).
- Statistics: t-stats are on the daily portfolio series. The in-sample (IS) and out-of-sample (OOS) split is
  fixed in advance. Each variant's deflated Sharpe uses its family's variant count and the variance of the IS
  Sharpes across those variants.
- Data: Yahoo bars refreshed today, Nov 30:
  - 5-minute bars, 65 full sessions from Aug 26 to Nov 25, 2026.
  - Hourly bars, about 700 full sessions from Jan 2024 to Nov 25, 2026.
  - Daily bars: 3x funds from 2009/2010, underlying ETFs from 1993/1999/2000, and the 10-year stock panel.
- Large-cap universe: on 5-minute bars, a fixed top 100 by dollar volume as of 2026-08-25. On hourly and daily
  bars, a point-in-time top 100, 200 or 500 each day.
- Known bias: the stock panel holds only names listed today (survivorship).

## 1. Closing momentum, last 10 to 15 minutes (`close_momo.py`, 20 variants)
The day-so-far direction at 15:45 or 15:50 picks the trade: in a 3x-fund pair (UPRO/SPXU, TQQQ/SQQQ, TNA/TZA,
SOXL/SOXS, FAS), or the top or bottom 5 large caps with relative volume of 1.5 or more. Two filters were
tried: |day-so-far| of 1% or more, and relative volume of 1.2 or more. Both momentum and reversal directions
were tested. The exit is at the 16:00 close.

| Variant | IS bp/day | IS t | OOS bp/day | OOS t | DSR |
|---|---|---|---|---|---|
| Funds, momentum, 15:50, all days | -16.9 | -3.86 | +1.2 | +0.08 | 0.00 |
| Funds, momentum, 15:45, all days | -17.4 | -3.32 | -15.7 | -1.03 | 0.00 |
| Funds, reversal, 15:45, days with \|dsf\| >= 1% | +25.3 | +1.37 | +31.3 | +0.98 | 0.00 |
| Funds, reversal, 15:50, days with \|dsf\| >= 1% | +18.6 | +1.23 | -6.7 | -0.24 | 0.00 |
| Large caps, momentum top 5, 15:50 | -27.4 | -6.98 | -10.5 | -1.27 | 0.00 |

- The rebalancing story for leveraged ETFs does not show up as momentum. Before costs the last 10 minutes are
  about zero, and after costs momentum loses.
- The large-move reversal is the same family as the already-rejected 15:30 fade. With only 21 big days in
  sample, it is noise.

## 2. VWAP-deviation mean reversion (`vwap_mr.py`, `vwap_hourly.py`, 10 variants)
The rule buys a large cap that is k sigma below its session VWAP after 10:30. It buys at the next bar's open,
then exits with a limit sell at the VWAP level known at entry, or at the close. The day's portfolio is the
first 3 signals.
- **5-minute bars (65 sessions, sigma from the intraday volume-weighted band, k = 2, 2.5, 3):** trades lose
  18 to 28 bp each *before* costs. Prices that stretch below VWAP keep falling. Net results range from -15 to
  -40 bp/day IS and are negative OOS.
- **Hourly bars (about 650 signal days, sigma = 20-session same-bar std, k = 2, 3):** trades earn about 0 bp
  gross, so after costs they lose 22 to 27 bp/day IS (t from -2.4 to -4.7). OOS is -10 to +11 bp (|t| < 2).
  DSR is 0.00.

## 3. Calendar and event days, open to close on 3x funds (`calendar_intraday.py`, 28 variants)
Each flag holds the bull basket (UPRO/TQQQ/TNA/SOXL/FAS) or the bear basket (SPXU/SQQQ/TZA/SOXS) from the
open to the close. The side was chosen on 2010-2017 and judged on 2018-2026. A pre-2010 check uses 3x the
underlying ETFs.

| Flag (chosen side) | IS bp | IS t | OOS bp | OOS t | pre-2010 bp (t) | DSR |
|---|---|---|---|---|---|---|
| Pre-holiday (bull) | +20.1 | +0.87 | +17.9 | +0.59 | -11.2 (-0.39) | 0.19 |
| Day after opex (bull) | +19.1 | +0.78 | +17.2 | +0.73 | -35.3 (-1.11) | 0.17 |
| Opex day (bear) | +6.3 | +0.27 | +75.4 | +2.16 | +47.8 (+2.34) | 0.07 |
| Turn of month (bear) | -6.9 | -0.52 | -41.9 | -2.50 | -16.1 | 0.01 |
| FOMC day (bull) | +1.4 | +0.04 | -39.2 | -0.90 | +85.9 (+1.48) | 0.04 |
| Weekdays, jobs day, post-holiday | all IS \|t\| < 1 | | | | | <= 0.08 |
| Every day, bull basket (control) | -6.9 | -1.21 | -8.2 | -1.20 | | |
| Every day, bear basket (control) | -20.8 | -3.57 | -16.8 | -2.27 | | |

- No flag reaches t = 1 in-sample.
- The calendar effects known from overnight and close-to-close studies do not appear in the day session.
- Holding 3x funds from open to close loses money on average. That is the same overnight-versus-intraday
  split already in the README.
- The opex-day bear basket is positive in two of the three periods but is flat in-sample. Watch it only; it
  is not a candidate.

## 4. Other literature families (`other_ideas.py`, 7 variants)

| Idea | Gross bp/day | IS net bp (t) | OOS net bp (t) | DSR |
|---|---|---|---|---|
| Open-to-close persistence, top 10 by 20-session mean (top 500) | -4.3 | -27.5 (-4.75) | -19.6 (-2.21) | 0.00 |
| Same, 60-session mean | -6.7 | -29.4 (-4.89) | -22.6 (-2.39) | 0.00 |
| Weekday seasonality, top 10, 8 or 20 weeks (Keloharju et al.) | -5.6 / -3.7 | -28 / -25 (about -4.5) | -21 / -22 (about -2.6) | 0.00 |
| Same-slot seasonality, first hour (Heston-Korajczyk-Sadka) | -3.5 | -19.9 (-3.24) | -30.5 (-2.95) | 0.00 |
| Same-slot seasonality, last half hour (HKS) | **+4.3** | -20.2 (-10.2) | -6.9 (-1.83) | 0.00 |
| Pre-FOMC morning, UPRO+TQQQ 9:30 to 13:30 (23 events) | -21.6 | +5.0 (+0.21) | -71.5 (-3.13) | 0.00 |

- **The only real effect found:** last-half-hour same-slot seasonality replicates in liquid names. The top 10
  beat the universe by 4.2 bp per half hour (spread t = 3.2).
- That edge is about one fifth of a 20 bp round trip, so a long-only $1,000 account cannot harvest it.

## Conclusions
1. Four more daytime families have failed after realistic costs: closing momentum, VWAP reversion, day-session
   calendar effects, and intraday persistence or seasonality. Across three rounds, every daytime family tested
   on this account's constraints has now failed. The exception is the cash-day gap-down reversal pilot, which
   is already registered.
2. The effects that do survive in the data are cross-sectional spreads of a few basis points, such as HKS
   seasonality and overnight persistence. They are an order of magnitude below the cost of a long-only round
   trip on small tickets.
3. Recommendation:
   - Do not start any new daytime live trial.
   - Keep the day session in cash, or use it only for the pre-registered gap-down pilot.
   - Put research effort into the overnight model, where the premium actually accrues.
4. Limitations:
   - The 5-minute tests have only 65 sessions.
   - Hourly bars cannot isolate 15:50 to 16:00.
   - FOMC, CPI and jobs dates are typed from memory (see `overnight/calendar_flags.py`).
   - The stock panel is survivorship-biased (only names listed today), which flatters long-only results, so
     the negatives here are conservative.
