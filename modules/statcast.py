# -*- coding: utf-8 -*-
"""
modules/statcast.py
Coleta e processa dados Statcast pitch a pitch via pybaseball.
Gera perfis de pitcher, perfis de rebatedor vs mão, matchup detalhado.
"""

import warnings
import numpy as np
import pandas as pd

from modules.utils import to_float, safe_div, safe_mean, VALORES_NEUTROS

try:
    from pybaseball import statcast
    PYBASEBALL_OK = True
except Exception:
    PYBASEBALL_OK = False

SWINGING = {"swinging_strike", "swinging_strike_blocked", "foul_tip"}
CALLED_K = {"called_strike"}
K_EVENTS  = {"strikeout", "strikeout_double_play"}
BB_EVENTS = {"walk", "intent_walk", "hit_by_pitch"}
HIT_EVENTS = {"single", "double", "triple", "home_run"}

PITCH_NAMES = {
    "FF": "4-Seam", "SI": "Sinker", "FC": "Cutter",
    "SL": "Slider", "ST": "Sweeper", "CU": "Curveball",
    "KC": "Knuckle Curve", "CH": "Changeup", "FS": "Splitter",
    "FO": "Forkball", "KN": "Knuckleball",
}


def load_statcast(start_dt, end_dt):
    if not PYBASEBALL_OK:
        return pd.DataFrame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = statcast(start_dt=start_dt, end_dt=end_dt)
    if df is None or df.empty:
        return pd.DataFrame()
    for col in ["pitcher", "batter"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def prepare_statcast(df):
    if df is None or df.empty:
        return pd.DataFrame()

    keep = [
        "game_date", "player_name", "pitcher", "batter",
        "pitch_type", "p_throws", "stand", "description", "events",
        "woba_value", "estimated_woba_using_speedangle",
        "launch_speed", "launch_angle", "release_speed",
        "home_team", "away_team", "inning", "inning_topbot",
    ]
    cols = [c for c in keep if c in df.columns]
    out = df[cols].copy()

    for c in ["pitch_type", "description", "events"]:
        if c in out.columns:
            out[c] = out[c].fillna("")

    for c in ["woba_value", "estimated_woba_using_speedangle", "release_speed"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        else:
            out[c] = np.nan

    out["is_whiff"]        = out["description"].isin(SWINGING)
    out["is_called_strike"]= out["description"].isin(CALLED_K)
    out["is_csw"]          = out["is_whiff"] | out["is_called_strike"]
    out["is_k_event"]      = out["events"].isin(K_EVENTS)
    out["is_bb_event"]     = out["events"].isin(BB_EVENTS)
    out["is_hit_event"]    = out["events"].isin(HIT_EVENTS)
    out["is_hr"]           = out["events"].eq("home_run")
    out["is_pa"]           = out["events"].astype(str).str.len() > 0
    return out


def pitcher_profile(df, pitcher_id):
    neutral = {
        "p_hand": None, "pitches": 0, "pa": 0,
        "era_proxy": VALORES_NEUTROS["era"],
        "fip_proxy": VALORES_NEUTROS["fip"],
        "k_pct": VALORES_NEUTROS["k_pct"],
        "bb_pct": 0.085, "hr_pa": 0.030,
        "swstr_pct": VALORES_NEUTROS["swstr_pct"],
        "csw_pct": VALORES_NEUTROS["csw_pct"],
        "xwoba_allowed": VALORES_NEUTROS["xwoba"],
        "woba_allowed":  VALORES_NEUTROS["woba"],
        "k9": VALORES_NEUTROS["k9"],
        "velo_avg": 93.0,
        "arsenal": pd.DataFrame(),
    }
    if df is None or df.empty or pitcher_id is None:
        return neutral

    try:
        pdf = df[df["pitcher"] == int(pitcher_id)].copy()
    except Exception:
        return neutral

    if pdf.empty:
        return neutral

    total = len(pdf)
    pa    = pdf[pdf["is_pa"]]
    pac   = len(pa)

    k_pct    = safe_div(pa["is_k_event"].sum(), pac, VALORES_NEUTROS["k_pct"])
    bb_pct   = safe_div(pa["is_bb_event"].sum(), pac, 0.085)
    hr_pa    = safe_div(pa["is_hr"].sum(), pac, 0.030)
    swstr    = safe_div(pdf["is_whiff"].sum(), total, VALORES_NEUTROS["swstr_pct"])
    csw      = safe_div(pdf["is_csw"].sum(), total, VALORES_NEUTROS["csw_pct"])
    xwoba    = safe_mean(pdf["estimated_woba_using_speedangle"], VALORES_NEUTROS["xwoba"])
    woba     = safe_mean(pa["woba_value"], VALORES_NEUTROS["woba"])
    velo     = safe_mean(pdf.get("release_speed", pd.Series(dtype=float)), 93.0)
    fip      = 3.10 + 13 * hr_pa + 3 * bb_pct - 2 * k_pct
    k9       = k_pct * 27

    p_hand = None
    if "p_throws" in pdf.columns:
        mode = pdf["p_throws"].dropna().mode()
        if len(mode) > 0:
            p_hand = mode.iloc[0]

    arsenal = (
        pdf.groupby("pitch_type").agg(
            pitches   = ("pitch_type", "size"),
            whiff_rate= ("is_whiff", "mean"),
            csw_rate  = ("is_csw", "mean"),
            xwoba_all = ("estimated_woba_using_speedangle", "mean"),
            velo_avg  = ("release_speed", "mean"),
        ).reset_index()
    )
    arsenal["usage"] = arsenal["pitches"] / max(total, 1)
    arsenal["pitch_name"] = arsenal["pitch_type"].map(PITCH_NAMES).fillna(arsenal["pitch_type"])
    arsenal = arsenal.sort_values("usage", ascending=False)

    return {
        "p_hand": p_hand, "pitches": total, "pa": pac,
        "era_proxy": to_float(fip * 1.05, VALORES_NEUTROS["era"]),
        "fip_proxy": to_float(fip, VALORES_NEUTROS["fip"]),
        "k_pct": to_float(k_pct, VALORES_NEUTROS["k_pct"]),
        "bb_pct": to_float(bb_pct, 0.085),
        "hr_pa":  to_float(hr_pa, 0.030),
        "swstr_pct": to_float(swstr, VALORES_NEUTROS["swstr_pct"]),
        "csw_pct":   to_float(csw, VALORES_NEUTROS["csw_pct"]),
        "xwoba_allowed": to_float(xwoba, VALORES_NEUTROS["xwoba"]),
        "woba_allowed":  to_float(woba, VALORES_NEUTROS["woba"]),
        "k9":    to_float(k9, VALORES_NEUTROS["k9"]),
        "velo_avg": to_float(velo, 93.0),
        "arsenal": arsenal,
    }


def batter_profile(df, batter_id, pitcher_hand=None):
    neutral = {
        "stand": None, "pa": 0,
        "woba": VALORES_NEUTROS["woba"],
        "xwoba": VALORES_NEUTROS["xwoba"],
        "iso": VALORES_NEUTROS["iso"],
        "k_pct": VALORES_NEUTROS["k_pct"],
        "bb_pct": 0.085, "whiff_pct": VALORES_NEUTROS["swstr_pct"],
        "ops": VALORES_NEUTROS["ops"],
    }
    if df is None or df.empty or batter_id is None:
        return neutral
    try:
        bdf = df[df["batter"] == int(batter_id)].copy()
    except Exception:
        return neutral

    if pitcher_hand in ["L", "R"] and "p_throws" in bdf.columns:
        sub = bdf[bdf["p_throws"] == pitcher_hand]
        if len(sub) >= 15:
            bdf = sub

    if bdf.empty:
        return neutral

    pa    = bdf[bdf["is_pa"]]
    pac   = len(pa)
    total = len(bdf)

    woba  = safe_mean(pa["woba_value"], VALORES_NEUTROS["woba"])
    xwoba = safe_mean(bdf["estimated_woba_using_speedangle"], VALORES_NEUTROS["xwoba"])
    k_pct = safe_div(pa["is_k_event"].sum(), pac, VALORES_NEUTROS["k_pct"])
    bb_pct= safe_div(pa["is_bb_event"].sum(), pac, 0.085)
    whiff = safe_div(bdf["is_whiff"].sum(), total, VALORES_NEUTROS["swstr_pct"])

    iso = VALORES_NEUTROS["iso"]
    if pac > 0:
        s  = (pa["events"] == "single").sum()
        d  = (pa["events"] == "double").sum()
        tr = (pa["events"] == "triple").sum()
        hr = (pa["events"] == "home_run").sum()
        hits = s + d + tr + hr
        tb   = s + 2*d + 3*tr + 4*hr
        avg  = safe_div(hits, pac, 0.240)
        slg  = safe_div(tb, pac, 0.400)
        iso  = max(slg - avg, 0)
        ops  = to_float(avg + (bb_pct / (1 - bb_pct + 1e-6)) * 0.3 + slg, VALORES_NEUTROS["ops"])
    else:
        ops = VALORES_NEUTROS["ops"]

    stand = None
    if "stand" in bdf.columns:
        mode = bdf["stand"].dropna().mode()
        if len(mode) > 0:
            stand = mode.iloc[0]

    return {
        "stand": stand, "pa": pac,
        "woba":  to_float(woba, VALORES_NEUTROS["woba"]),
        "xwoba": to_float(xwoba, VALORES_NEUTROS["xwoba"]),
        "iso":   to_float(iso, VALORES_NEUTROS["iso"]),
        "k_pct": to_float(k_pct, VALORES_NEUTROS["k_pct"]),
        "bb_pct":to_float(bb_pct, 0.085),
        "whiff_pct": to_float(whiff, VALORES_NEUTROS["swstr_pct"]),
        "ops":   to_float(ops, VALORES_NEUTROS["ops"]),
    }


def lineup_matchup(df, lineup_df, opp_pitcher_id):
    """
    Retorna (lineup_summary_df, pitcher_profile, pitch_details_df).
    Sempre retorna 3 valores para compatibilidade com o dashboard.
    """
    prof = pitcher_profile(df, opp_pitcher_id)
    p_hand = prof.get("p_hand")
    rows = []
    empty_details = pd.DataFrame()

    if lineup_df is None or lineup_df.empty:
        return pd.DataFrame(), prof, empty_details

    for _, b in lineup_df.iterrows():
        bp = batter_profile(df, b.get("batter_id"), p_hand)
        rows.append({
            "ordem":           b.get("batting_order"),
            "rebatedor":       b.get("batter_name"),
            "batter_id":       b.get("batter_id"),
            "platoon":         f"{p_hand or '?'}P x {bp.get('stand') or '?'}B",
            "woba_vs_hand":    bp["woba"],
            "xwoba_vs_hand":   bp["xwoba"],
            "iso":             bp["iso"],
            "k_pct":           bp["k_pct"],
            "whiff_pct":       bp["whiff_pct"],
            "ops":             bp["ops"],
            "pa_amostra":      bp["pa"],
        })
    return pd.DataFrame(rows), prof, empty_details


def auto_bullpen(df, schedule_df, min_pitches=80):
    if df is None or df.empty:
        return pd.DataFrame()
    d = df.copy()
    if "inning" in d.columns:
        d["inning_num"] = pd.to_numeric(d["inning"], errors="coerce")
        pen = d[d["inning_num"] >= 6].copy()
    else:
        pen = d.copy()
    if pen.empty:
        pen = d.copy()

    rows = []
    if schedule_df is None or schedule_df.empty:
        return pd.DataFrame()

    teams = []
    for _, g in schedule_df.iterrows():
        teams.append((g.get("home_abbr"), g.get("home_team")))
        teams.append((g.get("away_abbr"), g.get("away_team")))

    for abbr, name in teams:
        if abbr is None:
            continue
        mask = pen.get("home_team", pd.Series(dtype=str)) == abbr
        if hasattr(pen, "away_team"):
            mask2 = pen.get("away_team", pd.Series(dtype=str)) == abbr
            tdf = pen[mask | mask2].copy()
        else:
            tdf = pen[mask].copy()

        pitches = len(tdf)
        tpa = tdf[tdf["is_pa"]] if "is_pa" in tdf.columns else pd.DataFrame()
        pac  = len(tpa)

        k_pct = safe_div(tpa["is_k_event"].sum() if not tpa.empty else 0, pac, 0.225)
        bb_pct= safe_div(tpa["is_bb_event"].sum() if not tpa.empty else 0, pac, 0.085)
        hr_pa = safe_div(tpa["is_hr"].sum()        if not tpa.empty else 0, pac, 0.030)
        swstr = safe_div(tdf["is_whiff"].sum()     if not tdf.empty else 0, pitches, 0.110)
        csw   = safe_div(tdf["is_csw"].sum()       if not tdf.empty else 0, pitches, 0.280)
        fip   = 3.10 + 13 * hr_pa + 3 * bb_pct - 2 * k_pct

        rows.append({
            "team": name, "abbr": abbr,
            "bullpen_era":     to_float(fip * 1.05, 4.20),
            "bullpen_fip":     to_float(fip, 4.20),
            "bullpen_k_pct":   to_float(k_pct, 0.225),
            "bullpen_swstr":   to_float(swstr, 0.110),
            "bullpen_csw":     to_float(csw, 0.280),
            "fonte":           "auto_statcast",
            "pitches_amostrados": pitches,
        })
    return pd.DataFrame(rows)


def get_bullpen(bullpen_df, team_name, abbr):
    neutral = {
        "bullpen_era": 4.20, "bullpen_fip": 4.20,
        "bullpen_k_pct": 0.225, "fonte": "neutro",
    }
    if bullpen_df is None or bullpen_df.empty:
        return neutral
    df = bullpen_df.copy()
    row = pd.DataFrame()
    if "abbr" in df.columns:
        row = df[df["abbr"].astype(str).str.upper() == str(abbr).upper()]
    if row.empty and "team" in df.columns:
        from modules.utils import normalize_name
        df["_n"] = df["team"].astype(str).apply(normalize_name)
        row = df[df["_n"] == normalize_name(team_name)]
    if row.empty:
        return neutral
    r = row.iloc[0]
    return {
        "bullpen_era":   to_float(r.get("bullpen_era",   4.20), 4.20),
        "bullpen_fip":   to_float(r.get("bullpen_fip",   4.20), 4.20),
        "bullpen_k_pct": to_float(r.get("bullpen_k_pct", 0.225), 0.225),
        "fonte": r.get("fonte", "csv"),
    }
