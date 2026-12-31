# Strategy experiments report

All games use 4 players, base Colonist rules with no player trading, duplicate boards (one board and dice seed in all 4 seat rotations), and seeded randomness. Win rates are out of 4 seats, so 25% is the break-even rate.

Run time: 1041 s. Tournament size: 250000 boards x 4 rotations = 1000000 games per tournament.

## E1: Hand-written strategies

Each board seats 4 of the 7 strategies at random.

| Strategy | Win rate | 95% CI | Elo | Avg VP | Longest Road in wins | Largest Army in wins | Cities per win |
|---|---|---|---|---|---|---|---|
| OwsPlus | 37.3% | 37.2-37.5% | 1593 | 7.83 | 9% | 59% | 3.21 |
| Balanced | 31.3% | 31.2-31.5% | 1554 | 7.30 | 40% | 14% | 3.27 |
| BoardAdaptive | 27.3% | 27.2-27.4% | 1526 | 7.46 | 53% | 22% | 2.63 |
| PortMaster | 26.4% | 26.3-26.5% | 1519 | 6.92 | 38% | 13% | 3.28 |
| CityEngine | 21.9% | 21.8-22.0% | 1482 | 7.19 | 14% | 27% | 3.74 |
| RoadBuilder | 17.1% | 17.0-17.2% | 1434 | 7.10 | 93% | 3% | 1.79 |
| DevCardRush | 13.6% | 13.5-13.6% | 1391 | 6.43 | 5% | 96% | 1.84 |

## E2: Tuning

Coordinate ascent on the weights of each fixed strategy, against a field of the other 5 hand-written strategies (3000 boards per evaluation). The held-out column uses new seeds (10000 boards).

| Strategy | Hand-written | Tuned (tuning seeds) | Tuned (held-out seeds) | Changed weights |
|---|---|---|---|---|
| Balanced | 33.9% | 46.2% | 33.0% -> 45.3% | pip_weight 1.00->1.20, diversity 3.00->4.50, scarcity 1.00->1.50, number_spread 0.50->0.75, port_generic 1.00->1.50, port_specific 0.50->0.75, city_pri 1.00->0.48, dev_pri 0.50->0.62, longest_road_drive 0.30->0.45 |
| OwsPlus | 37.8% | 45.0% | 37.8% -> 44.0% | scarcity 1.00->1.50, port_generic 1.00->1.50, port_specific 0.50->0.94, city_pri 1.30->0.62, settle_pri 0.90->1.35, road_pri 0.40->0.60 |
| DevCardRush | 13.0% | 23.9% | 13.3% -> 23.7% | pip_weight 1.00->0.60, scarcity 1.00->1.50, port_generic 1.00->1.88, city_pri 0.80->1.20, dev_pri 1.80->1.08, longest_road_drive 0.00->0.30 |
| CityEngine | 21.8% | 27.3% | 22.6% -> 27.8% | pip_weight 1.00->0.48, diversity 1.00->1.50, number_spread 0.50->0.94, port_generic 1.00->1.50, road_pri 0.40->0.24 |
| RoadBuilder | 18.8% | 29.0% | 18.4% -> 28.3% | pip_weight 1.00->0.48, diversity 1.50->2.81, scarcity 1.00->1.50, port_specific 0.50->0.94, road_pri 1.00->0.48, dev_pri 0.30->0.38, longest_road_drive 1.00->0.60, army_drive 0.00->0.30 |
| PortMaster | 27.3% | 40.7% | 28.3% -> 40.5% | pip_weight 1.00->1.50, diversity 0.30->0.56, scarcity 1.00->1.50, port_generic 1.50->2.81, port_specific 3.00->2.40, city_pri 1.00->0.48, road_pri 0.60->0.36, dev_pri 0.50->0.75 |

### Tuned tournament

| Strategy | Win rate | 95% CI | Elo | Avg VP | Longest Road in wins | Largest Army in wins | Cities per win |
|---|---|---|---|---|---|---|---|
| Balanced | 33.0% | 32.9-33.1% | 1562 | 7.72 | 57% | 17% | 2.40 |
| OwsPlus | 31.2% | 31.1-31.3% | 1550 | 7.61 | 13% | 56% | 2.95 |
| PortMaster | 29.1% | 28.9-29.2% | 1535 | 7.42 | 41% | 33% | 2.46 |
| BoardAdaptive | 26.2% | 26.1-26.3% | 1514 | 7.43 | 58% | 21% | 2.50 |
| RoadBuilder | 19.0% | 18.9-19.1% | 1451 | 7.10 | 90% | 4% | 1.96 |
| CityEngine | 18.4% | 18.3-18.5% | 1446 | 6.88 | 20% | 44% | 3.44 |
| DevCardRush | 18.0% | 17.9-18.1% | 1442 | 6.81 | 9% | 92% | 2.23 |

Seat win share: 27.3% / 25.5% / 24.2% / 23.0%.

## E3: Openings (tuned tournament)

| Starting mix | Win rate |
|---|---|
| Ore+wheat heavy (half or more of pips) | 25.0% (24.9-25.0%, n=1602348) |
| Wood+brick heavy (half or more of pips) | 22.8% (22.8-22.9%, n=1190475) |
| Neither | 27.1% (27.0-27.2%, n=1226667) |
| No wood | 22.4% (22.3-22.5%, n=939754) |
| No brick | 23.1% (23.0-23.2%, n=1107131) |
| No sheep | 19.9% (19.8-20.0%, n=680751) |
| No wheat | 17.1% (17.0-17.3%, n=303963) |
| No ore | 18.9% (18.8-19.0%, n=872287) |

Starting pips of winners minus losers: wood +0.08, brick +0.04, sheep +0.04, wheat +0.08, ore +0.46.

The Longest Road holder won 41.3% of the games with a winner. The Largest Army holder won 36.4%.

## E4: Tactic modules

Base: tuned Balanced with no tactic modules. Each row switches on one module. Field: the 6 tuned fixed strategies. 10000 boards x 4 rotations per row.

| Tactic module | Win rate | Change against no modules |
|---|---|---|
| (none) | 27.9% | - |
| robber_leader | 28.9% | +1.0 points (significant) |
| robber_phase_resource | 27.8% | -0.1 points (not significant) |
| monopoly_timing | 28.2% | +0.3 points (not significant) |
| dev_budget | 27.5% | -0.4 points (not significant) |
| no_double_play | 27.8% | -0.1 points (not significant) |
| late_longest_road | 27.8% | -0.1 points (not significant) |
| early_knights | 28.2% | +0.3 points (not significant) |
| avoid_discard | 32.2% | +4.3 points (significant) |
| save_closing_cards | 27.6% | -0.3 points (not significant) |
| standard (robber_leader + avoid_discard) | 33.0% | +5.1 points (significant) |
| all modules | 30.6% | +2.7 points (significant) |

## E5: BoardAdaptive

Same field and seeds for each candidate.

| Candidate | Win rate |
|---|---|
| BoardAdaptive | 27.5% (27.1-28.0%, n=40000) |
| Balanced (best tuned fixed) | 33.0% (32.6-33.5%, n=40000) |
| Easy NPC | 0.5% (0.4-0.5%, n=40000) |

Medium tier: **Balanced**.

## Hypotheses

| Hypothesis | Result | Evidence |
|---|---|---|
| H1: order Balanced > OWS > RoadBuilder > DevCardRush > PortMaster | NOT SUPPORTED | tuned: Balanced 33.0% > OwsPlus 31.2% > PortMaster 29.1% > RoadBuilder 19.0% > CityEngine 18.4% > DevCardRush 18.0%; hand-written: OwsPlus 37.3% > Balanced 31.3% > PortMaster 26.4% > CityEngine 21.9% > RoadBuilder 17.1% > DevCardRush 13.6% |
| H2: ore+grain-heavy starts beat wood+brick-heavy starts | SUPPORTED | 25.0% (24.9-25.0%, n=1602348) against 22.8% (22.8-22.9%, n=1190475) |
| H3: no wool helps, no ore hurts most | NOT SUPPORTED | no wool 19.9% (19.8-20.0%, n=680751), no ore 18.9% (18.8-19.0%, n=872287), worst missing resource: wheat |
| H4: wheat is the most important resource | NOT SUPPORTED | largest winner-loser pip gap: ore (+0.46); no wheat 17.1% (17.0-17.3%, n=303963) |
| H5: port specialization is a net loss | NOT SUPPORTED | PortMaster 29.1% (CI 28.9-29.2%) |
| H6: tuning moves OWS and DevCardRush to more expansion and fewer dev cards | SUPPORTED | OwsPlus settle 0.90->1.35, dev 0.80->0.80; DevCardRush dev 1.80->1.08 |
| H7: seat 1 wins above 25%, seat 4 below 25% | SUPPORTED | 27.3% / 25.5% / 24.2% / 23.0% |
| H8: Longest Road holder wins 56-61% of games | NOT SUPPORTED | 41.3% |
| H9: BoardAdaptive beats every fixed strategy | NOT SUPPORTED | 27.5% against 33.0% |
| H10: each tactic module increases the win rate | NOT SUPPORTED | 2 of 9 modules gave a significant gain |

## Tuning log

```
  Balanced: start 33.9%
    pip_weight 1.00 -> 1.50: 33.9% -> 39.4%
    diversity 3.00 -> 4.50: 39.4% -> 40.0%
    scarcity 1.00 -> 1.50: 40.0% -> 40.5%
    number_spread 0.50 -> 0.75: 40.5% -> 41.0%
    port_generic 1.00 -> 1.50: 41.0% -> 41.3%
    port_specific 0.50 -> 0.75: 41.3% -> 41.7%
    city_pri 1.00 -> 0.60: 41.7% -> 44.7%
    longest_road_drive 0.30 -> 0.45: 44.7% -> 45.0%
    pip_weight 1.50 -> 1.20: 45.0% -> 45.4%
    city_pri 0.60 -> 0.48: 45.4% -> 45.7%
    dev_pri 0.50 -> 0.62: 45.7% -> 46.2%
  OwsPlus: start 37.8%
    scarcity 1.00 -> 1.50: 37.8% -> 38.2%
    port_generic 1.00 -> 1.50: 38.2% -> 38.7%
    port_specific 0.50 -> 0.75: 38.7% -> 38.9%
    city_pri 1.30 -> 0.78: 38.9% -> 42.0%
    settle_pri 0.90 -> 1.35: 42.0% -> 43.6%
    road_pri 0.40 -> 0.60: 43.6% -> 44.4%
    port_specific 0.75 -> 0.94: 44.4% -> 44.7%
    city_pri 0.78 -> 0.62: 44.7% -> 45.0%
  DevCardRush: start 13.0%
    pip_weight 1.00 -> 0.60: 13.0% -> 13.6%
    scarcity 1.00 -> 1.50: 13.6% -> 14.0%
    port_generic 1.00 -> 1.50: 14.0% -> 14.3%
    city_pri 0.80 -> 1.20: 14.3% -> 22.3%
    dev_pri 1.80 -> 1.08: 22.3% -> 23.5%
    longest_road_drive 0.00 -> 0.30: 23.5% -> 23.7%
    port_generic 1.50 -> 1.88: 23.7% -> 23.9%
  CityEngine: start 21.8%
    pip_weight 1.00 -> 0.60: 21.8% -> 24.6%
    diversity 1.00 -> 1.50: 24.6% -> 25.1%
    number_spread 0.50 -> 0.75: 25.1% -> 25.6%
    port_generic 1.00 -> 1.50: 25.6% -> 25.9%
    road_pri 0.40 -> 0.24: 25.9% -> 26.7%
    pip_weight 0.60 -> 0.48: 26.7% -> 27.1%
    number_spread 0.75 -> 0.94: 27.1% -> 27.3%
  RoadBuilder: start 18.8%
    pip_weight 1.00 -> 0.60: 18.8% -> 20.8%
    diversity 1.50 -> 2.25: 20.8% -> 22.4%
    scarcity 1.00 -> 1.50: 22.4% -> 22.8%
    port_specific 0.50 -> 0.75: 22.8% -> 23.0%
    road_pri 1.00 -> 0.60: 23.0% -> 23.3%
    longest_road_drive 1.00 -> 0.60: 23.3% -> 24.1%
    army_drive 0.00 -> 0.30: 24.1% -> 24.3%
    pip_weight 0.60 -> 0.48: 24.3% -> 25.7%
    diversity 2.25 -> 2.81: 25.7% -> 26.4%
    port_specific 0.75 -> 0.94: 26.4% -> 26.7%
    road_pri 0.60 -> 0.48: 26.7% -> 27.2%
    dev_pri 0.30 -> 0.38: 27.2% -> 29.0%
  PortMaster: start 27.3%
    pip_weight 1.00 -> 1.50: 27.3% -> 33.7%
    diversity 0.30 -> 0.45: 33.7% -> 34.5%
    scarcity 1.00 -> 1.50: 34.5% -> 35.3%
    port_generic 1.50 -> 2.25: 35.3% -> 35.8%
    city_pri 1.00 -> 0.60: 35.8% -> 38.0%
    road_pri 0.60 -> 0.36: 38.0% -> 38.7%
    dev_pri 0.50 -> 0.75: 38.7% -> 39.4%
    diversity 0.45 -> 0.56: 39.4% -> 39.7%
    port_generic 2.25 -> 2.81: 39.7% -> 39.9%
    port_specific 3.00 -> 2.40: 39.9% -> 40.3%
    city_pri 0.60 -> 0.48: 40.3% -> 40.7%
```
