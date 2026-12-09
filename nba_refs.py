"""
NBA referees and home/road whistles, 2016-17 to 2025-26.

Data: ESPN team box scores (sportsdataverse-data GitHub release
"espn_nba_team_boxscores", files team_box_YYYY.parquet, 2016-2026).
ESPN "season" YYYY = the season ending in YYYY (2026 = 2025-26).
season_type 2 = regular season, 3 = playoffs, 5 = play-in (excluded).

Parts
  1. Home teams: regression of the home team's whistle differential on
     every regular-season home game 2016-17..2025-26, applied to the
     2026 playoffs. Residual = actual - expected, averaged by team.
  2. Road teams: regression of fouls per 100 possessions on every regular
     season and playoff team-game 2016-17..2025-26, then paired home vs
     road tests in playoffs vs regular season.

Run:  python nba_refs.py   (reads ./data, writes ./output)
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

BLUE, RED = "#2563c9", "#d1403a"
INK, MUTED, GRID = "#1f2328", "#5b6470", "#e6e8eb"
FIRST, LAST = 2017, 2026          # ESPN seasons 2016-17 .. 2025-26 (10 seasons)
TEAMS = ['ATL', 'BKN', 'BOS', 'CHA', 'CHI', 'CLE', 'DAL', 'DEN', 'DET', 'GS', 'HOU',
         'IND', 'LAC', 'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NO', 'NY', 'OKC', 'ORL',
         'PHI', 'PHX', 'POR', 'SA', 'SAC', 'TOR', 'UTAH', 'WSH']
EAST = {'ATL', 'BKN', 'BOS', 'CHA', 'CHI', 'CLE', 'DET', 'IND', 'MIA', 'MIL', 'NY',
        'ORL', 'PHI', 'TOR', 'WSH'}
FULL = {'ATL': 'Hawks', 'BOS': 'Celtics', 'CLE': 'Cavaliers', 'DEN': 'Nuggets',
        'DET': 'Pistons', 'HOU': 'Rockets', 'LAL': 'Lakers', 'MIN': 'Timberwolves',
        'NY': 'Knicks', 'OKC': 'Thunder', 'ORL': 'Magic', 'PHI': '76ers', 'PHX': 'Suns',
        'POR': 'Trail Blazers', 'SA': 'Spurs', 'TOR': 'Raptors'}
BUBBLE_START = pd.Timestamp("2020-07-30")   # Orlando bubble: no real home court


def slabel(s):
    return f"{s-1}-{str(s)[2:]}"


# ---------------------------------------------------------------- load
def load():
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(DATA, "team_box_*.parquet")))],
                  ignore_index=True)
    d = d[d.season_type.isin([2, 3])]
    d = d[d.team_abbreviation.isin(TEAMS) & d.opponent_team_abbreviation.isin(TEAMS)].copy()
    d["game_date"] = pd.to_datetime(d.game_date)
    for c in ["fouls", "field_goals_made", "field_goals_attempted", "free_throws_attempted",
              "offensive_rebounds", "defensive_rebounds", "turnovers", "team_turnovers",
              "total_turnovers", "three_point_field_goals_attempted", "team_score",
              "opponent_team_score"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # total turnovers = player + team turnovers. The 2017-18 regular season is
    # missing the team turnover column, so the average team turnovers from all
    # other team-games in the files (~0.66 per team-game) is added instead.
    # The 2015-16 file is used only for this average.
    avg_team_tov = (d.total_turnovers - d.turnovers).dropna().mean()
    d["tov"] = d.total_turnovers.fillna(d.turnovers + avg_team_tov)

    # NBA Cup final (Dec, Las Vegas) is not a regular-season game: it is the
    # 83rd game for both finalists. Drop it.
    rs = d[d.season_type == 2]
    cnt = rs.groupby(["season", "team_abbreviation"]).game_id.nunique()
    over = cnt[cnt > 82].reset_index()
    drop = []
    for s, g in over.groupby("season"):
        t = set(g.team_abbreviation)
        cand = rs[(rs.season == s) & rs.team_abbreviation.isin(t) & rs.opponent_team_abbreviation.isin(t)
                  & (rs.game_date.dt.month == 12)]
        drop += list(cand.sort_values("game_date").game_id.unique()[-1:])
    d = d[~d.game_id.isin(drop)]

    # one row per team-game with opponent stats attached
    opp = d[["game_id", "team_abbreviation", "fouls", "field_goals_made", "field_goals_attempted",
             "free_throws_attempted", "offensive_rebounds", "defensive_rebounds", "tov",
             "three_point_field_goals_attempted"]].rename(
        columns=lambda c: c if c == "game_id" else "o_" + c)
    d = d.merge(opp, left_on=["game_id", "opponent_team_abbreviation"],
                right_on=["game_id", "o_team_abbreviation"])

    def poss(fga, fta, orb, odrb, fgm, tov):
        return fga + 0.4 * fta - 1.07 * (orb / (orb + odrb)) * (fga - fgm) + tov
    p_t = poss(d.field_goals_attempted, d.free_throws_attempted, d.offensive_rebounds,
               d.o_defensive_rebounds, d.field_goals_made, d.tov)
    p_o = poss(d.o_field_goals_attempted, d.o_free_throws_attempted, d.o_offensive_rebounds,
               d.defensive_rebounds, d.o_field_goals_made, d.o_tov)
    d["poss"] = 0.5 * (p_t + p_o)                      # Basketball-Reference game estimate
    d["pf100"] = 100 * d.fouls / d.poss               # fouls called ON this team
    d["opf100"] = 100 * d.o_fouls / d.poss            # fouls called on the opponent
    d["playoff"] = (d.season_type == 3).astype(int)
    d["home"] = (d.team_home_away == "home").astype(int)
    d["margin"] = d.team_score - d.opponent_team_score
    d["abs_margin"] = d.margin.abs()
    d["close"] = (d.abs_margin <= 5).astype(int)
    d["bubble"] = ((d.season == 2020) & (d.game_date >= BUBBLE_START)).astype(int)
    d["three_rate"] = d.three_point_field_goals_attempted / d.field_goals_attempted

    # rest days (team), capped at 4
    d = d.sort_values(["team_abbreviation", "season", "game_date"])
    d["rest"] = d.groupby(["team_abbreviation", "season"]).game_date.diff().dt.days.fillna(4).clip(1, 4)
    d["b2b"] = (d.rest == 1).astype(int)

    # season style profile from that season's REGULAR season (how the team plays)
    rsd = d[d.season_type == 2]
    prof = rsd.groupby(["season", "team_abbreviation"]).agg(
        commit=("pf100", "mean"), drawn=("opf100", "mean"), style3=("three_rate", "mean"),
        pts=("team_score", "sum"), opts=("opponent_team_score", "sum"), P=("poss", "sum")).reset_index()
    prof["net"] = 100 * (prof.pts - prof.opts) / prof.P
    prof = prof[["season", "team_abbreviation", "commit", "drawn", "style3", "net"]]
    d = d.merge(prof, on=["season", "team_abbreviation"])
    d = d.merge(prof.rename(columns={"team_abbreviation": "opponent_team_abbreviation", "commit": "o_commit",
                                     "drawn": "o_drawn", "style3": "o_style3", "net": "o_net"}),
                on=["season", "opponent_team_abbreviation"])
    d["net_diff"] = d.net - d.o_net
    o_rest = d[["game_id", "team_abbreviation", "rest", "b2b"]].rename(
        columns={"team_abbreviation": "opponent_team_abbreviation", "rest": "o_rest", "b2b": "o_b2b"})
    d = d.merge(o_rest, on=["game_id", "opponent_team_abbreviation"])
    return d


# ---------------------------------------------------------------- part 1
P1_FORMULA = ("wdiff ~ poss + abs_margin + net_diff + commit + drawn + o_commit + o_drawn"
              " + style3 + o_style3 + rest + o_rest + b2b + o_b2b + C(season)")


def part1(d):
    w = d[(d.season.between(FIRST, LAST)) & (d.home == 1) & (d.bubble == 0)].copy()
    # whistle differential for the home team, per 100 possessions:
    # fouls called on the road team minus fouls called on the home team
    w["wdiff"] = w.opf100 - w.pf100
    train = w[w.playoff == 0]
    m = smf.ols(P1_FORMULA, data=train).fit(cov_type="HC1")
    po = w[w.playoff == 1].copy()
    po["expected"] = m.predict(po)
    po["resid"] = po.wdiff - po.expected

    t26 = po[po.season == LAST].groupby("team_abbreviation").agg(
        resid=("resid", "mean"), sd=("resid", "std"), n=("resid", "size"),
        actual=("wdiff", "mean"), expected=("expected", "mean")).reset_index()
    t26["se"] = t26.sd / np.sqrt(t26.n)
    t26["p"] = [stats.ttest_1samp(po[(po.season == LAST) & (po.team_abbreviation == t)].resid, 0).pvalue
                for t in t26.team_abbreviation]
    t26["conf"] = np.where(t26.team_abbreviation.isin(EAST), "East", "West")
    t26 = t26.sort_values("resid", ascending=False).reset_index(drop=True)
    t26.round(3).to_csv(os.path.join(OUT, "home_whistle_residuals_2026_playoffs.csv"), index=False)

    by_season = po.groupby("season").resid.agg(["mean", "std", "size"])
    by_season["p"] = [stats.ttest_1samp(po[po.season == s].resid, 0).pvalue for s in by_season.index]
    all26 = po[po.season == LAST].resid
    return m, t26, by_season, dict(
        n_train=int(len(train)), r2=float(m.rsquared),
        rs_home_edge_actual=float(train.wdiff.mean()),
        playoff_home_edge_actual_2026=float(po[po.season == LAST].wdiff.mean()),
        playoff_home_expected_2026=float(po[po.season == LAST].expected.mean()),
        mean_resid_2026=float(all26.mean()), n_2026=int(len(all26)),
        p_2026=float(stats.ttest_1samp(all26, 0).pvalue),
        p_wilcoxon_2026=float(stats.wilcoxon(all26).pvalue),
        mean_resid_2017_2025=float(po[po.season < LAST].resid.mean()),
        resid_by_season={slabel(s): round(float(r["mean"]), 2) for s, r in by_season.iterrows()},
        coefs={k: round(float(v), 4) for k, v in m.params.items() if not k.startswith("C(")})


def chart_residuals(t26, info):
    fig, ax = plt.subplots(figsize=(13, 6), dpi=150)
    x = np.arange(len(t26))
    cols = [BLUE if c == "East" else RED for c in t26.conf]
    ax.bar(x, t26.resid, 0.72, color=cols, zorder=3)
    ax.axhline(0, color=INK, lw=0.9, zorder=4)
    for i, r in t26.iterrows():
        off = 0.25 if r.resid >= 0 else -0.25
        ax.text(i, r.resid + off, f"{r.resid:+.1f}", ha="center",
                va="bottom" if r.resid >= 0 else "top", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{FULL.get(t, t)}\n({n} home)" for t, n in zip(t26.team_abbreviation, t26.n)],
                       fontsize=8.5)
    ax.set_ylabel("Home whistle residual (fouls per 100 possessions)\nactual minus expected")
    fig.text(0.01, 0.965, "Which 2026 playoff teams got a friendlier home whistle than expected?",
             fontsize=13, color=INK, va="top")
    fig.text(0.01, 0.915, "Home whistle = fouls on visitor minus fouls on home team, per 100 possessions. Expected value from a "
            "model of 10 regular seasons (2016-17 to 2025-26)\ncontrolling for pace, score margin, team strength, each team's "
            "foul tendencies, 3-point style, rest and season. Above 0 = more favorable than expected.",
            fontsize=8.5, color=MUTED, va="top")
    ax.legend(handles=[Patch(color=BLUE, label="Eastern Conference"), Patch(color=RED, label="Western Conference")],
              loc="upper right", frameon=False, fontsize=9)
    lo, hi = t26.resid.min(), t26.resid.max()
    ax.set_ylim(lo - 1.5, hi + 1.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    fig.savefig(os.path.join(OUT, "chart1_home_whistle_residuals_2026.png"), facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- part 2
P2_FORMULA = ("pf100 ~ poss + abs_margin + net_diff + commit + o_drawn + style3 + o_style3"
              " + rest + o_rest + b2b + o_b2b + C(season):C(playoff)")


def part2(d):
    a = d[d.season.between(FIRST, LAST) & (d.bubble == 0)].copy()
    m = smf.ols(P2_FORMULA, data=a).fit(cov_type="HC1")
    a["resid"] = m.resid
    # one row per game: residual for home team and road team
    hm = a[a.home == 1][["game_id", "season", "playoff", "resid", "pf100"]].rename(
        columns={"resid": "r_home", "pf100": "pf100_home"})
    rd = a[a.home == 0][["game_id", "resid", "pf100"]].rename(columns={"resid": "r_road", "pf100": "pf100_road"})
    g = hm.merge(rd, on="game_id")
    g["gap_adj"] = g.r_road - g.r_home          # model-adjusted: extra fouls on road team
    g["gap_raw"] = g.pf100_road - g.pf100_home

    res = {}
    for lab, sub in [("regular_season", g[g.playoff == 0]), ("playoffs", g[g.playoff == 1]),
                     ("playoffs_2026", g[(g.playoff == 1) & (g.season == LAST)])]:
        t = stats.ttest_rel(sub.r_road, sub.r_home)
        w = stats.wilcoxon(sub.r_road, sub.r_home)
        res[lab] = dict(games=int(len(sub)), raw_gap_per100=float(sub.gap_raw.mean()),
                        adj_gap_per100=float(sub.gap_adj.mean()),
                        ci95=[float(x) for x in stats.t.interval(0.95, len(sub) - 1, sub.gap_adj.mean(),
                                                                stats.sem(sub.gap_adj))],
                        paired_t=float(t.statistic), p_paired_t=float(t.pvalue), p_wilcoxon=float(w.pvalue))
    po, rs = g[g.playoff == 1].gap_adj, g[g.playoff == 0].gap_adj
    welch = stats.ttest_ind(po, rs, equal_var=False)
    res["playoff_minus_rs_game_level"] = dict(diff=float(po.mean() - rs.mean()), welch_t=float(welch.statistic),
                                              p=float(welch.pvalue))
    # season-paired: does each season's playoff gap differ from the same season's RS gap?
    sg = g.groupby(["season", "playoff"]).gap_adj.mean().unstack().dropna()
    pt = stats.ttest_rel(sg[1], sg[0])
    pw = stats.wilcoxon(sg[1], sg[0])
    res["season_paired"] = dict(seasons=int(len(sg)), mean_diff=float((sg[1] - sg[0]).mean()),
                                paired_t=float(pt.statistic), p_paired_t=float(pt.pvalue),
                                p_wilcoxon=float(pw.pvalue),
                                by_season={slabel(s): [round(float(r[0]), 2), round(float(r[1]), 2)]
                                           for s, r in sg.iterrows()})
    res["model_r2"] = float(m.rsquared)
    res["model_n"] = int(len(a))
    res["coefs"] = {k: round(float(v), 4) for k, v in m.params.items() if not k.startswith("C(")}

    # per-season means for the chart (pace-adjusted: fouls per 100 possessions)
    per = a.groupby(["playoff", "season", "home"]).pf100.mean().unstack()
    return g, res, per


def chart_home_road(per, res):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), dpi=150, sharey=True)
    seasons = list(range(FIRST, LAST + 1))
    gaps = {}
    for ax, (pl, name) in zip(axes, [(1, "Playoffs"), (0, "Regular season")]):
        t = per.loc[pl].reindex(seasons)
        x = np.arange(len(seasons))
        ok = t[1].notna().values
        for i in x[ok]:
            ax.plot([i, i], [t[1].iloc[i], t[0].iloc[i]], color="#9aa3ad", lw=1.6, zorder=2)
        ax.scatter(x[ok], t[1].values[ok], s=60, color=BLUE, zorder=4, edgecolor="white", linewidth=1.5)
        ax.scatter(x[ok], t[0].values[ok], s=60, color=RED, zorder=4, edgecolor="white", linewidth=1.5)
        for col, c in [(1, BLUE), (0, RED)]:
            b = np.polyfit(x[ok], t[col].values[ok], 1)
            ax.plot(x, np.polyval(b, x), color=c, lw=1.8, ls=(0, (5, 3)), alpha=0.9, zorder=3)
        if not ok.all():
            for i in x[~ok]:
                ax.text(i, 0.30, "bubble\n(no home\ncourt)", ha="center", va="center",
                        fontsize=7.5, color=MUTED, transform=ax.get_xaxis_transform())
        gap = float((t[0] - t[1]).mean())
        gaps[name] = gap
        ax.text(0.97, 0.96, f"Avg gap, {int(ok.sum())} seasons: {gap:+.2f}/100 poss", transform=ax.transAxes, ha="right",
                va="top", fontsize=10, color=INK,
                bbox=dict(boxstyle="round,pad=0.5,rounding_size=0.8", fc="white", ec="#9aa3ad", lw=1))
        ax.set_title(name, loc="left", fontsize=12, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([slabel(s) for s in seasons], rotation=45, ha="right", fontsize=9)
        ax.set_xlabel("Season")
        ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, markersize=8, label="fouls on home team"),
                           Line2D([], [], marker="o", ls="", color=RED, markersize=8, label="fouls on away team")],
                  loc="lower left", frameon=True, facecolor="white", edgecolor="#d0d4d9", fontsize=9)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    lo, hi = np.nanmin(per.values), np.nanmax(per.values)
    axes[0].set_ylim(lo - 1.1, hi + 1.0)
    fig.text(0.01, 0.01, "Gap = fouls on away team minus fouls on home team, per 100 possessions (positive = road team "
             "whistled more). 2019-20 playoffs omitted: Orlando bubble, no home court. Dashed lines = linear trend.",
             fontsize=8.5, color=MUTED)
    axes[0].set_ylabel("Personal fouls called per 100 possessions (per team)")
    fig.suptitle("Home/road foul gap over the past decade, playoffs vs regular season", x=0.01, ha="left",
                 fontsize=15, color=INK, y=0.995)
    fig.text(0.01, 0.925, f"Fouls per 100 possessions, 2016-17 to 2025-26. Playoff avg gap: {gaps['Playoffs']:+.2f}. "
             f"Regular season avg gap: {gaps['Regular season']:+.2f}.", fontsize=10.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.03, 1, 0.91])
    fig.savefig(os.path.join(OUT, "chart2_home_road_fouls_playoffs_vs_regular_season.png"), facecolor="white")
    plt.close(fig)
    return gaps


def main():
    d = load()
    m1, t26, by_season, info1 = part1(d)
    g, res2, per = part2(d)
    chart_residuals(t26, info1)
    gaps = chart_home_road(per, res2)

    out = dict(
        part1_home_whistle=dict(info1, teams_2026=t26.round(3).to_dict(orient="records")),
        part2_home_vs_road=res2,
        chart_gaps_per100=gaps,
    )
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps({k: v for k, v in out.items()}, indent=1, default=float)[:9000])


if __name__ == "__main__":
    main()
