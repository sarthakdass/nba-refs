# NBA Referees and home/away game whistles

Folder contents: `nba_refs.py` (all code), `data/` (ESPN team box scores, one parquet file per season, 2015-16 to 2025-26, plus a small Basketball-Reference supplement), `output/` (charts, CSVs, `results.json`).

## Data and its limits

- **Source.** ESPN team box scores, published as `team_box_YYYY.parquet` on the sportsdataverse-data GitHub release `espn_nba_team_boxscores`. Each row is one team in one game. It includes personal fouls, home/away, and the shooting, rebound and turnover stats needed to estimate possessions.
- **2026 playoffs are complete.** The data covers the 2025-26 regular season (Oct 21 to Apr 12) and all 85 playoff games through Finals Game 6 on June 13, 2026. I excluded play-in games, all-star games, and the NBA Cup final.
- **Possessions are estimated.** The script uses Basketball-Reference's formula, FGA + 0.4·FTA − 1.07·ORB%·(FGA − FG) + TOV, averaged over both teams.
- **Two games ESPN skips were added from Basketball-Reference.** ESPN's files lack Knicks at Hawks on Jan 29, 2017 (139-142, four overtimes) and Nets at Celtics on Dec 31, 2017 (105-108). Their team totals come from the Basketball-Reference box scores (`data/basketball_reference_supplement.csv`), so 2016-17 and 2017-18 each have all 1,230 regular-season games. Basketball-Reference's per-game team averages match the combined data for the four teams involved (Hawks, Knicks, Nets, Celtics).
- **No referee names.** This file doesn't say which officials worked each game, so the study is about the whistle as a whole, not about individual referees or crews.
- **The 2020 Orlando bubble is excluded from all home/road work.** From July 30, 2020 on, no team had a real home court. In-season Cup games in Las Vegas are also nominally "home" games. There are only a few, so they were left in.
- **Fouls are total personal fouls called on a team, which excludes technical fouls.**

## 1. Home teams: did 2026 playoff home teams get a friendlier whistle than expected?

**Outcome (the "home whistle").** Fouls called on the visitor minus fouls called on the home team, per 100 possessions. Higher means more favorable to the home team.

**Model.** An ordinary least-squares regression fit on all 11,891 regular-season home games from 2016-17 to 2025-26. Its inputs are:

- **Pace:** possessions.
- **Game intensity:** final margin (close games draw more fouls) and the gap in the two teams' net ratings.
- **How the teams play:** each team's season rate of fouls committed and fouls drawn, and its 3-point attempt rate.
- **Environment:** rest days, back-to-backs, and season fixed effects. The season effects absorb rule changes and the 2020-21 fan restrictions.

The model is then applied to every 2026 playoff home game, using each team's 2025-26 regular-season profile. **Residual** = actual home whistle minus the model's expected home whistle.

Results:

- **The average regular-season home edge** is +0.34 fouls per 100 possessions.
- **In 2026 playoff home games**, the actual edge was +0.66 against +0.42 expected. That leaves an average residual of **+0.23 per 100 possessions (p = 0.60, 85 games)**, which is not distinguishable from zero.
- **Earlier playoffs:** the average residual for 2016-17 to 2024-25 was +0.33, so 2026 was not unusual.
- **By team,** the largest positive residuals were the Cavaliers (+1.6, 9 home games) and the Hawks (+1.3, 3 games). The largest negative residuals were the Suns (−1.6, 2 games) and the 76ers (−1.2, 5 games).
- **No team's residual is statistically significant.** Every p-value is above 0.2. With 2 to 12 home games per team and a game-to-game standard deviation of about 4 fouls per 100 possessions, the bars mostly show noise. The ranking should not be read as evidence that any team was favored.

Chart: `output/chart1_home_whistle_residuals_2026.png` (East in blue, West in red). Table: `output/home_whistle_residuals_2026_playoffs.csv`.

## 2. Road teams: are home and road teams treated differently in the playoffs vs the regular season?

**Model.** A regression of fouls per 100 possessions on all 25,282 team-games (regular season and playoffs) from 2016-17 to 2025-26, bubble excluded. It uses the same pace, intensity, 3-point style and rest inputs as part 1, with the team's own foul-committing rate and its opponent's foul-drawing rate as the team-style inputs, plus a separate baseline for each season × regular-season/playoff combination. Home/road is deliberately left out of the model. Each team's residual is how many more fouls it was called for than its circumstances predict.

**Paired test.** Each game pairs the road team's residual with the home team's residual.

| | Games | Road minus home gap (adjusted, per 100 poss) | 95% CI | Paired t p-value | Wilcoxon p-value |
|---|---|---|---|---|---|
| Regular season | 11,891 | **+0.32** | 0.24 to 0.41 | <0.0001 | <0.0001 |
| Playoffs (9 seasons) | 750 | **+0.69** | 0.36 to 1.02 | <0.0001 | <0.0001 |
| 2026 playoffs only | 85 | +0.65 | −0.25 to +1.56 | 0.15 | 0.17 |

**Is the playoff gap bigger than the regular-season gap?**

- **Game level:** the playoff gap is larger by +0.37 per 100 possessions (Welch t-test p = 0.03).
- **Season-paired:** comparing each season's playoff gap with the same season's regular-season gap gives a mean difference of +0.37 (paired t p = 0.056, Wilcoxon p = 0.055, 9 seasons). The playoff gap was larger in 8 of the 9 seasons.

What this means:

- **Road teams are called for more fouls than home teams after the controls,** about a third of a foul per 100 possessions in the regular season. That works out to roughly 0.3 fouls per game.
- **The gap is about twice as large in the playoffs,** around +0.7 per 100, roughly 0.65 fouls per game. The evidence that it really is larger is significant, about p = 0.03.
- **2026 was a normal playoff year for home/road treatment.** Its gap (+0.65) is close to the 9-season playoff average (+0.69) and isn't significant on its own.
- **Home advantage in foul calls doesn't necessarily prove referee bias.** Road teams may also play differently, if they are trailing more often or more tired.

**Chart** (`output/chart2_home_road_fouls_playoffs_vs_regular_season.png`): playoffs on the left, regular season on the right.

- Dots show raw fouls per 100 possessions: blue for the home team, red for the away team.
- Gray lines connect each season's pair, and dashed lines show each series' linear trend.
- The boxes give the average raw gap across seasons: **+0.66 per 100 possessions in the playoffs** (9 seasons) and **+0.34 in the regular season** (10 seasons).
- These raw gaps are almost identical to the model-adjusted gaps in the table above.
- The 2019-20 playoff point is blank because of the bubble.

## Conclusion

- **2026 playoff home teams did not get an unusually friendly whistle.** The actual home edge (+0.66 per 100 possessions) was close to the +0.42 the model expected, and the +0.23 residual is indistinguishable from zero (p = 0.60). No team's residual is statistically significant.
- **Road teams are called for more fouls than home teams,** by about a third of a foul per 100 possessions in the regular season (+0.32) and about twice that in the playoffs (+0.69).
- **The playoff gap is larger than the regular-season gap** by +0.37 per 100 possessions (p = 0.03), and 2026 (+0.65) looked like a normal playoff year.
- **A gap in calls is not proof of bias.** The data can't separate referee behavior from how road teams play, and it has no referee names, so it can't say anything about individual officials.

## Reproduce

```
pip install pandas pyarrow statsmodels scipy matplotlib
python nba_refs.py
```

All numbers are in `output/results.json`.
