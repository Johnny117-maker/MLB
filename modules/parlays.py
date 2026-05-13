# -*- coding: utf-8 -*-
"""
modules/parlays.py
Gerador de bilhetes tiered: Diamante / Ouro / Prata.
Combina ML, Over/Under e K's com EV+ em cada perna.
"""

import itertools
from modules.utils import american_to_decimal, decimal_to_american, to_float


def parlay_ev(legs):
    prob = 1.0
    dec  = 1.0
    for l in legs:
        prob *= l["prob"]
        dec  *= l["decimal_odds"]
    ev  = prob * dec - 1
    return {
        "prob_combined":    round(prob * 100, 2),
        "decimal_combined": round(dec, 2),
        "american_combined":decimal_to_american(dec),
        "ev_pct":           round(ev * 100, 2),
        "payout_per_100":   round(dec * 100, 0),
        "n_legs":           len(legs),
    }


def _kelly(prob, dec, fraction=0.12):
    b = dec - 1
    if b <= 0: return 0.0
    k = (b * prob - (1 - prob)) / b
    return round(max(0.0, k * fraction) * 100, 2)


def _valid(legs):
    pks = [l["game_pk"] for l in legs]
    return len(pks) == len(set(pks))


def _tier(legs, calc):
    high  = sum(1 for l in legs if l.get("confidence") == "ALTA")
    ev    = calc["ev_pct"]
    n     = len(legs)
    if high >= 2 and ev >= 8 and n <= 3: return "Diamante", "#F59E0B"
    if ev >= 5 and n <= 4:               return "Ouro",     "#FF5A1F"
    return "Prata", "#94A3B8"


def generate_parlays(
    ml_bets=None, ou_bets=None, ks_bets=None,
    max_legs=4, min_ev_leg=3.0, min_ev_total=3.0, max_parlays=6,
):
    ml_bets = ml_bets or []
    ou_bets = ou_bets or []
    ks_bets = ks_bets or []
    pool = []

    for a in ml_bets:
        if to_float(a.get("ev_pct"), 0) >= min_ev_leg and a.get("decimal_odds"):
            pool.append({
                "type": "ML", "game_pk": a["game_pk"],
                "match": a.get("match", ""),
                "pick": f"{a.get('team', '')} ML",
                "prob": to_float(a.get("prob"), 0.5),
                "decimal_odds": to_float(a.get("decimal_odds"), 1.909),
                "american_odds": a.get("american_odds", "-110"),
                "ev_pct": to_float(a.get("ev_pct"), 0),
                "confidence": a.get("confidence", "MÉDIA"),
            })

    for o in ou_bets:
        if to_float(o.get("edge_pct"), 0) >= min_ev_leg:
            direction = o.get("direction", "OVER")
            prob = to_float(o.get("prob_over" if direction == "OVER" else "prob_under"), 52) / 100
            pool.append({
                "type": "OU", "game_pk": o.get("game_pk", 0),
                "match": o.get("match", ""),
                "pick": f"{direction} {o.get('ou_line', 8.5)} Runs",
                "prob": prob,
                "decimal_odds": american_to_decimal(-110),
                "american_odds": "-110",
                "ev_pct": to_float(o.get("edge_pct"), 0),
                "confidence": o.get("confidence", "MÉDIA"),
            })

    for k in ks_bets:
        if to_float(k.get("edge_pct"), 0) >= min_ev_leg:
            direction = k.get("direction", "OVER")
            prob = to_float(k.get("prob_over" if direction == "OVER" else "prob_under"), 52) / 100
            pool.append({
                "type": "KS", "game_pk": k.get("game_pk", 0),
                "match": k.get("match", ""),
                "pick": f"{k.get('pitcher_name', 'Pitcher')} {direction} {k.get('linha', 5.5)} K's",
                "prob": prob,
                "decimal_odds": american_to_decimal(-115),
                "american_odds": "-115",
                "ev_pct": to_float(k.get("edge_pct"), 0),
                "confidence": k.get("confidence", "MÉDIA"),
            })

    if len(pool) < 2:
        return []

    pool = sorted(pool, key=lambda x: -x["ev_pct"])
    parlays = []

    for n in range(2, min(max_legs + 1, len(pool) + 1)):
        for combo in itertools.combinations(pool, n):
            legs = list(combo)
            if not _valid(legs): continue
            calc = parlay_ev(legs)
            if calc["ev_pct"] < min_ev_total: continue

            tier, color = _tier(legs, calc)
            pc = calc["prob_combined"] / 100
            stake = _kelly(pc, calc["decimal_combined"])

            parlays.append({
                "tier":          tier,
                "color_hex":     color,
                "legs": [{
                    "match":   l["match"],
                    "pick":    l["pick"],
                    "type":    l["type"],
                    "odds":    l["american_odds"],
                    "ev_pct":  l["ev_pct"],
                    "conf":    l["confidence"],
                } for l in legs],
                "n_legs":        calc["n_legs"],
                "prob_combined": calc["prob_combined"],
                "total_odds":    calc["american_combined"],
                "decimal":       calc["decimal_combined"],
                "ev_total":      f"+{calc['ev_pct']:.1f}%",
                "ev_pct":        calc["ev_pct"],
                "payout_1k":     f"R$ {calc['payout_per_100'] * 10:,.0f}",
                "stake":         f"{stake:.1f}% do bankroll",
            })

    tier_order = {"Diamante": 0, "Ouro": 1, "Prata": 2}
    parlays.sort(key=lambda x: (tier_order.get(x["tier"], 3), -x["ev_pct"]))

    seen, unique = set(), []
    for p in parlays:
        key = frozenset(l["pick"] for l in p["legs"])
        if key not in seen:
            seen.add(key)
            unique.append(p)

    return unique[:max_parlays]
