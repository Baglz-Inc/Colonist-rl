# E6: Trained agent openings and play style

The Hard agent plays 1 seat against 3 Medium bots. Duplicate boards rotate the agent through all 4 seats.
Win rates are for the agent seat. 25% is the break-even rate in a 4-player game.

Model: `models/hard.pt`. Games: 2000. Agent win rate: 38.6% (95% CI 36.4 to 40.7, n=2000).

## Openings

| Opening | Share of games | Agent win rate |
|---|---|---|
| ore+wheat heavy | 64.2% | 40.5% (95% CI 37.8 to 43.2, n=1284) |
| neither | 22.2% | 37.4% (95% CI 33.0 to 42.0, n=444) |
| wood+brick heavy | 13.6% | 31.2% (95% CI 26.0 to 37.0, n=272) |

## Missing starting resource

| Missing | Share of games | Agent win rate |
|---|---|---|
| no wood | 30.3% | 43.1% (95% CI 39.2 to 47.0, n=606) |
| no brick | 43.7% | 40.0% (95% CI 36.8 to 43.3, n=874) |
| no sheep | 31.1% | 33.5% (95% CI 29.9 to 37.3, n=621) |
| no wheat | 7.6% | 23.0% (95% CI 17.0 to 30.3, n=152) |
| no ore | 11.9% | 27.3% (95% CI 22.0 to 33.3, n=238) |

## Play style at the end of the game

| Style | Share of games | Agent win rate |
|---|---|---|
| army | 49.0% | 55.3% (95% CI 52.2 to 58.4, n=980) |
| longest road | 23.6% | 41.3% (95% CI 37.0 to 45.8, n=472) |
| mixed | 17.1% | 0.9% (95% CI 0.3 to 2.5, n=342) |
| cities | 6.2% | 23.6% (95% CI 16.9 to 31.8, n=123) |
| expansion | 4.2% | 2.4% (95% CI 0.7 to 8.4, n=83) |

Style rules, in this order: army if the agent has 3 or more knights or Largest Army; longest road if the road is 5 or more or the agent holds Longest Road; cities if the agent has 3 or more cities; expansion if the agent has 3 or more settlements; otherwise mixed.

Mean cities 2.03, mean settlements 1.51, mean knights 2.34, mean road length 4.24.
The agent held Longest Road in 15.8% of games and Largest Army in 44.9% of games.
