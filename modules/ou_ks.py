# -*- coding: utf-8 -*-
"""
modules/ou_ks.py
Over/Under de corridas e modelo de Strikeouts por pitcher.
"""
import math
from modules.utils import to_float, normal_cdf, get_park_factor, LEAGUE_RUNS, LEAGUE_AVG_K9, LEAGUE_AVG_KPCT


# ─── Over/Under ───────────────────────────────────────────────────────────────

def analyze_totals(home_sp, away_sp, home_bat, away_bat,
                   home_bullpen, away_bullpen, venue, ou_line=None):
    park = get_park_factor(venue)

    def g(d, *keys, default=4.20):
        for k in keys:
            v = d.get(k)
            if v is not None: return to_float(v, default)
        return default

    h_xfip = g(home_sp, "xfip", "fip", "era")
    a_xfip = g(away_sp, "xfip", "fip", "era")
    h_ip   = g(home_sp, "ip", default=0)
    a_ip   = g(away_sp, "ip", default=0)
    h_ops  = g(home_bat, "ops", default=0.720)
    a_ops  = g(away_bat, "ops", default=0.720)
    h_bera = g(home_bullpen, "bullpen_era", "era")
    a_bera = g(away_bullpen, "bullpen_era", "era")

    def sp_inn(ip):
        if ip >= 180: return 6.2
        if ip >= 130: return 5.8
        if ip >= 80:  return 5.4
        if ip >= 40:  return 5.0
        return ip > 0 and 4.5 or 5.0

    h_si = sp_inn(h_ip); h_bi = 9 - h_si
    a_si = sp_inn(a_ip); a_bi = 9 - a_si

    def proj(opp_xfip, ops, bp_era, sp_inn, bp_inn):
        r_sp = LEAGUE_RUNS * (opp_xfip / 4.20) * (ops / 0.720) * park * (sp_inn / 9)
        r_bp = LEAGUE_RUNS * (bp_era   / 4.20) * (ops / 0.720) * park * (bp_inn / 9)
        return round(r_sp + r_bp, 2)

    ph = proj(a_xfip, h_ops, a_bera, a_si, a_bi)
    pa = proj(h_xfip, a_ops, h_bera, h_si, h_bi)
    total = round(ph + pa, 2)
    line  = ou_line or round(total * 0.97, 1)

    std = 3.2
    z   = (total - line) / std
    p_over  = normal_cdf(z)
    p_under = 1 - p_over
    direction = "OVER" if p_over > 0.5 else "UNDER"
    main_prob = p_over if direction == "OVER" else p_under
    edge = round((main_prob - 0.5238) * 100, 2)

    diff = abs(total - line)
    score = (3 if diff >= 1.5 else 2 if diff >= 0.8 else 1) + \
            (3 if abs(edge) >= 8 else 2 if abs(edge) >= 5 else 1)
    conf = "ALTA" if score >= 5 else "MÉDIA" if score >= 3 else "BAIXA"

    linha_sug = round(round(total * 2) / 2, 1)
    lado_sug  = "OVER" if total >= linha_sug + 0.25 else "UNDER" if total <= linha_sug - 0.25 else "PUSH ~"

    return {
        "proj_home": ph, "proj_away": pa, "proj_total": total,
        "ou_line": line, "diff_vs_line": round(total - line, 2),
        "prob_over":  round(p_over * 100, 2),
        "prob_under": round(p_under * 100, 2),
        "direction": direction, "edge_pct": edge, "confidence": conf,
        "linha_sugerida": linha_sug, "lado_sugerido": lado_sug,
        "park_factor": round(park, 3), "park_name": venue,
        "home_xfip": round(h_xfip, 2), "away_xfip": round(a_xfip, 2),
        "home_ops": round(h_ops, 3),   "away_ops": round(a_ops, 3),
    }


# ─── Strikeouts ───────────────────────────────────────────────────────────────

def project_ks(pitcher_k9, opp_k_pct, pitcher_ip=0.0, is_home=True):
    opp_f  = max(0.6, min(1.6, opp_k_pct / LEAGUE_AVG_KPCT))
    adj_k9 = pitcher_k9 * opp_f * (1.02 if is_home else 0.99)
    ip_est = (6.2 if pitcher_ip >= 180 else 5.8 if pitcher_ip >= 130
              else 5.4 if pitcher_ip >= 80 else 5.0 if pitcher_ip >= 40 else 4.5)
    proj   = round(adj_k9 / 9.0 * ip_est, 1)
    linha  = max(3.5, round(round((proj - 0.5) * 2) / 2, 1))
    std    = 2.1
    z      = (proj - linha) / std
    p_over = normal_cdf(z)
    p_under= 1 - p_over
    direction = "OVER" if p_over > 0.52 else "UNDER"
    main  = p_over if direction == "OVER" else p_under
    edge  = round((main - 0.524) * 100, 2)

    score = (2 if pitcher_ip >= 80 else 1 if pitcher_ip >= 40 else 0) + \
            (2 if pitcher_k9 >= 10 else 1 if pitcher_k9 >= 8.5 else 0) + \
            (3 if abs(edge) >= 6 else 2 if abs(edge) >= 3 else 1)
    conf = "ALTA" if score >= 5 else "MÉDIA" if score >= 3 else "BAIXA"

    grade = ("Elite K's" if pitcher_k9 >= 11 and pitcher_ip >= 80
             else "High K's" if pitcher_k9 >= 10
             else "Above Avg" if pitcher_k9 >= 9
             else "Average" if pitcher_k9 >= 8
             else "Below Avg" if pitcher_k9 >= 7
             else "Low K's")

    return {
        "proj_ks": proj, "linha": linha,
        "prob_over": round(p_over * 100, 1),
        "prob_under": round(p_under * 100, 1),
        "direction": direction, "edge_pct": edge,
        "confidence": conf, "grade": grade,
        "adj_k9": round(adj_k9, 2), "ip_estimado": round(ip_est, 1),
    }


def analyze_game_ks(home_sp, away_sp, home_bat, away_bat):
    h_k9   = to_float(home_sp.get("k9",  LEAGUE_AVG_K9),  LEAGUE_AVG_K9)
    a_k9   = to_float(away_sp.get("k9",  LEAGUE_AVG_K9),  LEAGUE_AVG_K9)
    h_ip   = to_float(home_sp.get("ip",  0), 0)
    a_ip   = to_float(away_sp.get("ip",  0), 0)
    h_kpct = to_float(home_bat.get("kpct", LEAGUE_AVG_KPCT), LEAGUE_AVG_KPCT)
    a_kpct = to_float(away_bat.get("kpct", LEAGUE_AVG_KPCT), LEAGUE_AVG_KPCT)

    home_ks = project_ks(h_k9, a_kpct, h_ip, is_home=True)
    away_ks = project_ks(a_k9, h_kpct, a_ip, is_home=False)

    best = None
    candidates = [
        {"name": home_sp.get("name", "TBD"), **home_ks},
        {"name": away_sp.get("name", "TBD"), **away_ks},
    ]
    eligible = [c for c in candidates if abs(c["edge_pct"]) >= 3 and c["confidence"] != "BAIXA"]
    if eligible:
        best = max(eligible, key=lambda x: abs(x["edge_pct"]))

    return {
        "home_pitcher": {"name": home_sp.get("name", "TBD"), **home_ks},
        "away_pitcher": {"name": away_sp.get("name", "TBD"), **away_ks},
        "best_ks_bet":  best,
    }
