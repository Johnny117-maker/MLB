# -*- coding: utf-8 -*-
"""
modules/monte_carlo.py
Simulação Monte Carlo via Poisson (Dixon-Coles adaptado).
Combina RPG, OPS, ERA/FIP do pitcher, bullpen ERA e park factor.
"""

import numpy as np
from collections import Counter

from modules.utils import to_float, pythagorean_wp, LEAGUE_RUNS, get_park_factor


def calcular_lambda(
    team_rpg, team_obp, team_slg,
    sp_era, sp_fip, sp_xfip, sp_whip, sp_ip,
    bullpen_era, park_factor, home=True,
):
    ops        = max(to_float(team_obp, 0.320) + to_float(team_slg, 0.400), 0.01)
    ops_factor = ops / 0.720
    ataque     = to_float(team_rpg, LEAGUE_RUNS) * ops_factor

    sp_inn  = _sp_innings(to_float(sp_ip, 0))
    bp_inn  = 9.0 - sp_inn
    era_adj = to_float(sp_fip, 4.20) * 0.5 + to_float(sp_xfip, 4.20) * 0.3 + to_float(sp_era, 4.20) * 0.2
    era_adj = max(era_adj, 1.50)

    sp_runs = era_adj / 9 * sp_inn
    bp_runs = to_float(bullpen_era, 4.20) / 9 * bp_inn
    defesa  = (sp_runs + bp_runs) / LEAGUE_RUNS

    lam = ataque * defesa * to_float(park_factor, 1.0)
    if home:
        lam *= 1.03
    return round(max(0.5, min(15.0, lam)), 3)


def simular(lam_home, lam_away, n=10000, seed=42, ou_line=8.5):
    rng = np.random.default_rng(seed)
    home = rng.poisson(max(lam_home, 0.1), n)
    away = rng.poisson(max(lam_away, 0.1), n)
    tots = home + away

    hw = int((home > away).sum())
    aw = int((away > home).sum())
    em = int((home == away).sum())
    if em > 0 and (hw + aw) > 0:
        fh = hw / (hw + aw)
        hw += int(em * fh)
        aw  = n - hw

    prob_home  = hw / n
    prob_away  = aw / n
    prob_over  = float((tots > ou_line).mean())
    prob_under = 1 - prob_over

    p10, p25, p75, p90 = np.percentile(tots, [10, 25, 75, 90])

    top = [
        {"home": h, "away": a, "prob_pct": round(cnt / n * 100, 1)}
        for (h, a), cnt in Counter(zip(home.tolist(), away.tolist())).most_common(8)
    ]

    linhas = {}
    for line in [6.5, 7.5, 8.5, 9.5, 10.5, 11.5]:
        linhas[str(line)] = round(float((tots > line).mean() * 100), 1)

    def odds(p):
        p = max(0.001, min(0.999, p))
        return f"-{round(p/(1-p)*100)}" if p >= 0.5 else f"+{round((1-p)/p*100)}"

    return {
        "prob_home":      round(prob_home * 100, 2),
        "prob_away":      round(prob_away * 100, 2),
        "fair_odds_home": odds(prob_home),
        "fair_odds_away": odds(prob_away),
        "lambda_home":    lam_home,
        "lambda_away":    lam_away,
        "proj_total":     round(lam_home + lam_away, 2),
        "total_mean":     round(float(tots.mean()), 2),
        "total_std":      round(float(tots.std()), 2),
        "ou_line":        ou_line,
        "prob_over":      round(prob_over * 100, 2),
        "prob_under":     round(prob_under * 100, 2),
        "ou_direction":   "OVER" if prob_over > 0.5 else "UNDER",
        "p10": int(p10), "p25": int(p25), "p75": int(p75), "p90": int(p90),
        "top_placares":  top,
        "linhas_alt":    linhas,
        "n_sim":         n,
    }


def analisar(
    home_sp, away_sp, home_bat, away_bat,
    home_bullpen, away_bullpen,
    venue, ou_line=8.5, n=10000,
):
    park = get_park_factor(venue)

    def g(d, *keys, default=4.20):
        for k in keys:
            v = d.get(k)
            if v is not None: return to_float(v, default)
        return default

    lam_home = calcular_lambda(
        team_rpg=g(home_bat, "rpg", default=LEAGUE_RUNS),
        team_obp=g(home_bat, "obp", default=0.320),
        team_slg=g(home_bat, "slg", default=0.400),
        sp_era  =g(away_sp,  "era", default=4.20),
        sp_fip  =g(away_sp,  "fip", default=4.20),
        sp_xfip =g(away_sp,  "xfip", "fip", default=4.20),
        sp_whip =g(away_sp,  "whip", default=1.30),
        sp_ip   =g(away_sp,  "ip",   default=0),
        bullpen_era=g(away_bullpen, "bullpen_era", "era", default=4.20),
        park_factor=park, home=True,
    )
    lam_away = calcular_lambda(
        team_rpg=g(away_bat, "rpg", default=LEAGUE_RUNS),
        team_obp=g(away_bat, "obp", default=0.320),
        team_slg=g(away_bat, "slg", default=0.400),
        sp_era  =g(home_sp,  "era", default=4.20),
        sp_fip  =g(home_sp,  "fip", default=4.20),
        sp_xfip =g(home_sp,  "xfip", "fip", default=4.20),
        sp_whip =g(home_sp,  "whip", default=1.30),
        sp_ip   =g(home_sp,  "ip",   default=0),
        bullpen_era=g(home_bullpen, "bullpen_era", "era", default=4.20),
        park_factor=park, home=False,
    )

    mc = simular(lam_home, lam_away, n=n, ou_line=ou_line)

    pyth_h = pythagorean_wp(g(home_bat, "rpg", default=LEAGUE_RUNS),
                             g(home_bat, "ra",  default=LEAGUE_RUNS))
    pyth_a = pythagorean_wp(g(away_bat, "rpg", default=LEAGUE_RUNS),
                             g(away_bat, "ra",  default=LEAGUE_RUNS))
    pyth_blend = pyth_h / (pyth_h + pyth_a) if (pyth_h + pyth_a) > 0 else 0.5

    p_mc   = mc["prob_home"] / 100
    p_fin  = round(p_mc * 0.70 + pyth_blend * 0.30, 4)

    def odds(p):
        p = max(0.001, min(0.999, p))
        return f"-{round(p/(1-p)*100)}" if p >= 0.5 else f"+{round((1-p)/p*100)}"

    mc["prob_home_final"] = round(p_fin * 100, 2)
    mc["prob_away_final"] = round((1 - p_fin) * 100, 2)
    mc["fair_odds_home"]  = odds(p_fin)
    mc["fair_odds_away"]  = odds(1 - p_fin)
    mc["pyth_home"]       = round(pyth_h * 100, 2)
    mc["pyth_away"]       = round(pyth_a * 100, 2)
    mc["park_factor"]     = park
    return mc


def _sp_innings(ip):
    if ip >= 180: return 6.2
    if ip >= 130: return 5.8
    if ip >= 80:  return 5.4
    if ip >= 40:  return 5.0
    return 4.5
