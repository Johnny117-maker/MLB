# -*- coding: utf-8 -*-
"""
modules/utils.py
Helpers seguros compartilhados por todos os módulos.
"""

import math
import numpy as np
import pandas as pd


def to_float(x, default=0.0):
    try:
        if x is None: return float(default)
        if isinstance(x, float) and math.isnan(x): return float(default)
        v = float(x)
        return float(default) if math.isnan(v) or math.isinf(v) else v
    except Exception:
        return float(default)


def safe_div(a, b, default=0.0):
    try:
        b_ = to_float(b)
        return default if b_ == 0 else to_float(a) / b_
    except Exception:
        return default


def safe_mean(series, default=0.0):
    try:
        s = pd.to_numeric(series, errors="coerce").dropna()
        return to_float(s.mean(), default) if len(s) > 0 else default
    except Exception:
        return default


def normalize_name(name):
    if not isinstance(name, str): return ""
    return " ".join(name.lower().replace(".", "").replace(",", "").split())


def abrev(name):
    if not isinstance(name, str): return str(name)
    return name.split()[-1]


def pythagorean_wp(rs, ra, exp=1.83):
    rs = max(to_float(rs, 0.01), 0.01)
    ra = max(to_float(ra, 0.01), 0.01)
    return rs**exp / (rs**exp + ra**exp)


def normal_cdf(z):
    z = max(-4.0, min(4.0, z))
    t = 1.0 / (1.0 + 0.2316419 * abs(z))
    poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937
           + t * (-1.821255978 + t * 1.330274429))))
    p = 1.0 - (1.0 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * z * z) * poly
    return p if z >= 0 else 1.0 - p


def log5(p_a, p_b):
    p_a = min(max(to_float(p_a, 0.5), 0.01), 0.99)
    p_b = min(max(to_float(p_b, 0.5), 0.01), 0.99)
    den = p_a + p_b - 2 * p_a * p_b
    return 0.5 if den == 0 else (p_a - p_a * p_b) / den


def american_to_decimal(american):
    try:
        a = int(american)
        return round(a / 100 + 1, 4) if a > 0 else round(1 + 100 / abs(a), 4)
    except Exception:
        return 1.909


def decimal_to_american(decimal):
    try:
        d = float(decimal)
        return f"+{round((d-1)*100)}" if d >= 2.0 else f"-{round(100/(d-1))}"
    except Exception:
        return "-110"


PARK_FACTORS = {
    "Coors Field": 1.38, "Great American Ball Park": 1.15,
    "Yankee Stadium": 1.12, "Angel Stadium": 1.12,
    "Camden Yards": 1.10, "Oriole Park at Camden Yards": 1.10,
    "Rogers Centre": 1.09, "Citizens Bank Park": 1.08,
    "Fenway Park": 1.08, "American Family Field": 1.08,
    "Chase Field": 1.07, "Globe Life Field": 1.06,
    "Wrigley Field": 1.05, "Guaranteed Rate Field": 1.05, "Rate Field": 1.05,
    "Minute Maid Park": 1.04, "Daikin Park": 1.04,
    "Truist Park": 1.01, "Nationals Park": 1.01,
    "Target Field": 0.99, "Kauffman Stadium": 0.97,
    "Progressive Field": 0.98, "Busch Stadium": 0.96,
    "Comerica Park": 0.96, "Citi Field": 0.96,
    "PNC Park": 0.93, "loanDepot park": 0.92,
    "T-Mobile Park": 0.91, "Oracle Park": 0.89,
    "Dodger Stadium": 0.95, "Tropicana Field": 0.94,
    "Petco Park": 0.87, "Sutter Health Park": 0.96,
}


def get_park_factor(venue):
    if not venue: return 1.00
    if venue in PARK_FACTORS: return PARK_FACTORS[venue]
    v = venue.lower()
    for k, val in PARK_FACTORS.items():
        if any(w in v for w in k.lower().split() if len(w) > 4):
            return val
    return 1.00


LEAGUE_RUNS = 4.52
LEAGUE_AVG_K9 = 8.8
LEAGUE_AVG_KPCT = 22.4

VALORES_NEUTROS = {
    "era": 4.20, "fip": 4.20, "xfip": 4.20, "whip": 1.30,
    "k9": 8.8, "bb9": 3.2, "kpct": 22.4,
    "ops": 0.720, "obp": 0.320, "slg": 0.400,
    "woba": 0.320, "xwoba": 0.320, "iso": 0.160,
    "rpg": 4.35, "bullpen_era": 4.20, "bullpen_fip": 4.20,
    "swstr_pct": 0.110, "csw_pct": 0.280, "k_pct": 0.220,
    "park_factor": 1.00, "hr_factor": 1.00,
}
