# -*- coding: utf-8 -*-
"""
app_dashboard.py — MLB Fusion v3
Dashboard Streamlit completo: ML + Monte Carlo + OU + K's + EV + Kelly + Sharp + Parlays
"""

import io
import os
import warnings
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
import altair as alt

from modules.utils import (to_float, pythagorean_wp, get_park_factor,
                            LEAGUE_RUNS, VALORES_NEUTROS, abrev, normalize_name)
from modules.statcast  import (load_statcast, prepare_statcast, pitcher_profile,
                                lineup_matchup, auto_bullpen, get_bullpen)
from modules.monte_carlo import analisar as mc_analisar
from modules.ou_ks       import analyze_totals, analyze_game_ks, project_ks
from modules.ev_kelly    import full_game_ev
from modules.parlays     import generate_parlays
from modules.relatorios  import (relatorio_palpites_md, relatorio_palpites_txt,
                                  relatorio_corridas_md, relatorio_corridas_txt,
                                  resumo_csv, corridas_csv, to_excel)

MLB_API = "https://statsapi.mlb.com/api/v1"
PARK_COORDS = {
    "Yankee Stadium": (40.8296,-73.9262), "Fenway Park": (42.3467,-71.0972),
    "Wrigley Field": (41.9484,-87.6553),  "Coors Field": (39.7559,-104.9942),
    "Oracle Park": (37.7786,-122.3893),   "Dodger Stadium": (34.0739,-118.24),
    "Petco Park": (32.7073,-117.1566),    "Chase Field": (33.4455,-112.0667),
    "PNC Park": (40.4469,-80.0057),       "Citizens Bank Park": (39.9061,-75.1665),
    "loanDepot park": (25.7781,-80.2197), "T-Mobile Park": (47.5914,-122.3325),
    "Citi Field": (40.7571,-73.8458),     "Nationals Park": (38.873,-77.0074),
    "Kauffman Stadium": (39.0517,-94.4803),"Progressive Field": (41.4962,-81.6852),
    "Great American Ball Park": (39.0975,-84.5066), "Busch Stadium": (38.6226,-90.1928),
    "Globe Life Field": (32.7473,-97.0842),"Rogers Centre": (43.6414,-79.3894),
    "Target Field": (44.9817,-93.2776),   "Truist Park": (33.8908,-84.4678),
    "Comerica Park": (42.339,-83.0485),   "American Family Field": (43.028,-87.9712),
    "Angel Stadium": (33.8003,-117.8827), "Oriole Park at Camden Yards": (39.2839,-76.6217),
    "Tropicana Field": (27.7683,-82.6534),"Daikin Park": (29.7573,-95.3555),
}

FEATURES_ML_DEFAULT = [
    "home_win_rate_10","away_win_rate_10","home_runs_for_10","away_runs_for_10",
    "home_runs_against_10","away_runs_against_10","home_run_diff_10","away_run_diff_10",
    "diff_win_rate_10","diff_runs_for_10","diff_runs_against_10","diff_run_diff_10",
    "home_win_rate_20","away_win_rate_20","home_runs_for_20","away_runs_for_20",
    "home_runs_against_20","away_runs_against_20","home_run_diff_20","away_run_diff_20",
    "diff_win_rate_20","diff_run_diff_20",
    "home_momentum","away_momentum","diff_momentum",
    "pyth_home","pyth_away","pyth_diff","home_field_advantage",
]

FEAT_DEFAULTS = {
    "home_woba":0.320,"away_woba":0.320,"home_iso":0.160,"away_iso":0.160,
    "home_bullpen_fip":4.20,"away_bullpen_fip":4.20,
    "home_pitcher_k_pct":0.220,"away_pitcher_k_pct":0.220,
    "home_pitcher_swstr_pct":0.110,"away_pitcher_swstr_pct":0.110,
    "home_pitcher_csw_pct":0.280,"away_pitcher_csw_pct":0.280,
    "park_runs_factor":1.00,"park_hr_factor":1.00,
    "home_field_advantage":1,"pyth_home":0.50,"pyth_away":0.50,"pyth_diff":0.0,
    "home_momentum":0.0,"away_momentum":0.0,"diff_momentum":0.0,
    "era_diff":0,"fip_diff":0,"xfip_diff":0,"whip_diff":0,
    "ops_diff":0,"obp_diff":0,"slg_diff":0,"bullpen_diff":0,
    "lambda_diff":0,"is_lhp_matchup":0,"park_factor":1.0,
}


# ══════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_schedule(game_date):
    r = requests.get(f"{MLB_API}/schedule", params={
        "sportId":1,"date":game_date,"hydrate":"probablePitcher,team,venue"
    }, timeout=30)
    r.raise_for_status()
    rows = []
    for d in r.json().get("dates",[]):
        for g in d.get("games",[]):
            t = g.get("teams",{})
            h = t.get("home",{}).get("team",{}); a = t.get("away",{}).get("team",{})
            hp = t.get("home",{}).get("probablePitcher",{}) or {}
            ap = t.get("away",{}).get("probablePitcher",{}) or {}
            rows.append({
                "game_pk":game_date and g.get("gamePk"),
                "game_date":game_date,
                "status":g.get("status",{}).get("detailedState"),
                "venue":(g.get("venue") or {}).get("name"),
                "home_team":h.get("name"),"home_abbr":h.get("abbreviation"),
                "home_team_id":h.get("id"),
                "away_team":a.get("name"),"away_abbr":a.get("abbreviation"),
                "away_team_id":a.get("id"),
                "home_probable_pitcher":hp.get("fullName"),
                "home_probable_pitcher_id":hp.get("id"),
                "away_probable_pitcher":ap.get("fullName"),
                "away_probable_pitcher_id":ap.get("id"),
            })
    return pd.DataFrame(rows)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_feed(game_pk):
    try:
        r = requests.get(f"{MLB_API}/game/{int(game_pk)}/feed/live", timeout=30)
        return r.json()
    except Exception:
        return {}


def extract_lineup(feed, side):
    try:
        box = feed.get("liveData",{}).get("boxscore",{}).get("teams",{}).get(side,{})
        players = box.get("players",{})
        order   = box.get("battingOrder",[]) or []
        rows = []
        for idx, pid in enumerate(order, 1):
            p = players.get(f"ID{pid}",{})
            person = p.get("person",{})
            rows.append({"batting_order":idx,"batter_id":person.get("id"),
                         "batter_name":person.get("fullName"),
                         "position":(p.get("position") or {}).get("abbreviation")})
        return pd.DataFrame(rows)
    except Exception:
        return pd.DataFrame(columns=["batting_order","batter_id","batter_name","position"])


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_roster(team_id):
    try:
        r = requests.get(f"{MLB_API}/teams/{int(team_id)}/roster",
                         params={"rosterType":"active"}, timeout=20)
        rows = []
        for item in r.json().get("roster",[]):
            p = item.get("person",{}); pos = item.get("position",{})
            rows.append({"batter_id":p.get("id"),"batter_name":p.get("fullName"),
                         "position":pos.get("abbreviation"),
                         "position_type":pos.get("type")})
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df[df["position_type"].fillna("") != "Pitcher"].head(9)
            df["batting_order"] = range(1, len(df)+1)
        return df[["batting_order","batter_id","batter_name","position"]]
    except Exception:
        return pd.DataFrame(columns=["batting_order","batter_id","batter_name","position"])


@st.cache_data(ttl=3600, show_spinner=False)
def get_weather(game_date, venues):
    rows = []
    for venue in sorted(set(v for v in venues if isinstance(v, str))):
        latlon = PARK_COORDS.get(venue)
        if not latlon:
            rows.append({"park":venue,"temp_f":70.0,"wind_mph":0.0,"fonte":"neutro"}); continue
        lat, lon = latlon
        try:
            d = requests.get("https://api.open-meteo.com/v1/forecast", params={
                "latitude":lat,"longitude":lon,
                "hourly":"temperature_2m,wind_speed_10m",
                "temperature_unit":"fahrenheit","wind_speed_unit":"mph",
                "timezone":"auto","start_date":str(game_date),"end_date":str(game_date),
            }, timeout=20).json()
            hr = d.get("hourly",{})
            temps = hr.get("temperature_2m",[]) or []
            winds = hr.get("wind_speed_10m",[]) or []
            rows.append({"park":venue,
                "temp_f": float(np.nanmean(temps)) if temps else 70.0,
                "wind_mph": float(np.nanmean(winds)) * 0.35 if winds else 0.0,
                "fonte":"open-meteo"})
        except Exception:
            rows.append({"park":venue,"temp_f":70.0,"wind_mph":0.0,"fonte":"neutro"})
    return pd.DataFrame(rows)


def weather_for(df, venue, default_t=70, default_w=0):
    if df is None or df.empty: return default_t, default_w
    row = df[df["park"].str.lower() == str(venue).lower()]
    if row.empty: return default_t, default_w
    r = row.iloc[0]
    return to_float(r.get("temp_f"), default_t), to_float(r.get("wind_mph"), default_w)


def weather_factor(temp_f, wind_mph):
    f = 1.0
    f *= 1 + ((to_float(temp_f, 70) - 70) / 10) * 0.015
    f *= 1 + min(max(to_float(wind_mph, 0), -20), 25) * 0.006
    return min(max(f, 0.82), 1.25)


@st.cache_resource(show_spinner=False)
def load_models():
    paths = {"vencedor":"modelos/modelo_vencedor.joblib",
             "home_runs":"modelos/modelo_corridas_home.joblib",
             "away_runs":"modelos/modelo_corridas_away.joblib"}
    return {k: joblib.load(p) if os.path.exists(p) else None for k, p in paths.items()}


def load_estado():
    p = "dados/estado_times_mlb.csv"
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


def get_team_state(estado_df, team_name):
    neutro = {"win_rate_10":0.50,"runs_for_10":LEAGUE_RUNS,"runs_against_10":LEAGUE_RUNS,
              "run_diff_10":0.0,"win_rate_20":0.50,"runs_for_20":LEAGUE_RUNS,
              "runs_against_20":LEAGUE_RUNS,"run_diff_20":0.0}
    if estado_df is None or estado_df.empty: return neutro
    df = estado_df.copy()
    df["_n"] = df["team"].astype(str).apply(normalize_name)
    row = df[df["_n"] == normalize_name(team_name)]
    if row.empty: return neutro
    r = row.iloc[0]
    return {k: to_float(r.get(k), v) for k, v in neutro.items()}


def build_ml_features(row, hp, ap, hbull, abull, park_runs, park_hr, estado):
    hs = get_team_state(estado, row["home_team"])
    as_ = get_team_state(estado, row["away_team"])
    hrf=hs["runs_for_10"]; hra=hs["runs_against_10"]
    arf=as_["runs_for_10"]; ara=as_["runs_against_10"]

    data = {
        "home_win_rate_10":hs["win_rate_10"],"away_win_rate_10":as_["win_rate_10"],
        "home_runs_for_10":hrf,"away_runs_for_10":arf,
        "home_runs_against_10":hra,"away_runs_against_10":ara,
        "home_run_diff_10":hs["run_diff_10"],"away_run_diff_10":as_["run_diff_10"],
        "diff_win_rate_10":hs["win_rate_10"]-as_["win_rate_10"],
        "diff_runs_for_10":hrf-arf,"diff_runs_against_10":hra-ara,
        "diff_run_diff_10":hs["run_diff_10"]-as_["run_diff_10"],
        "home_win_rate_20":hs["win_rate_20"],"away_win_rate_20":as_["win_rate_20"],
        "home_runs_for_20":hs["runs_for_20"],"away_runs_for_20":as_["runs_for_20"],
        "home_runs_against_20":hs["runs_against_20"],"away_runs_against_20":as_["runs_against_20"],
        "home_run_diff_20":hs["run_diff_20"],"away_run_diff_20":as_["run_diff_20"],
        "diff_win_rate_20":hs["win_rate_20"]-as_["win_rate_20"],
        "diff_run_diff_20":hs["run_diff_20"]-as_["run_diff_20"],
        "home_momentum":hs["win_rate_10"]-hs["win_rate_20"],
        "away_momentum":as_["win_rate_10"]-as_["win_rate_20"],
        "diff_momentum":(hs["win_rate_10"]-hs["win_rate_20"])-(as_["win_rate_10"]-as_["win_rate_20"]),
        "pyth_home":pythagorean_wp(hrf,hra),"pyth_away":pythagorean_wp(arf,ara),
        "pyth_diff":pythagorean_wp(hrf,hra)-pythagorean_wp(arf,ara),
        "home_field_advantage":1,
        # v1/v2 compat
        "home_bullpen_fip":to_float(hbull.get("bullpen_fip"),4.20),
        "away_bullpen_fip":to_float(abull.get("bullpen_fip"),4.20),
        "home_pitcher_k_pct":to_float(hp.get("k_pct"),0.220),
        "away_pitcher_k_pct":to_float(ap.get("k_pct"),0.220),
        "home_pitcher_swstr_pct":to_float(hp.get("swstr_pct"),0.110),
        "away_pitcher_swstr_pct":to_float(ap.get("swstr_pct"),0.110),
        "home_pitcher_csw_pct":to_float(hp.get("csw_pct"),0.280),
        "away_pitcher_csw_pct":to_float(ap.get("csw_pct"),0.280),
        "park_runs_factor":to_float(park_runs,1.0),"park_hr_factor":to_float(park_hr,1.0),
        "home_woba":0.320,"away_woba":0.320,"home_iso":0.160,"away_iso":0.160,
    }
    return pd.DataFrame([data])


def predict_ml(models, X):
    out = {"prob_mandante_ml":np.nan,"corridas_mandante_ml":np.nan,
           "corridas_visitante_ml":np.nan,"ml_disponivel":False}

    def safe_X(features):
        missing = [f for f in features if f not in X.columns]
        Xc = X.copy()
        for f in missing:
            Xc[f] = FEAT_DEFAULTS.get(f, 0.0)
        return Xc[features]

    if models.get("vencedor"):
        try:
            pack = models["vencedor"]
            out["prob_mandante_ml"] = to_float(pack["modelo"].predict_proba(
                safe_X(pack["features"]))[:,1][0], 0.5)
            out["ml_disponivel"] = True
        except Exception:
            pass
    if models.get("home_runs"):
        try:
            pack = models["home_runs"]
            out["corridas_mandante_ml"] = to_float(pack["modelo"].predict(
                safe_X(pack["features"]))[0], LEAGUE_RUNS)
        except Exception:
            pass
    if models.get("away_runs"):
        try:
            pack = models["away_runs"]
            out["corridas_visitante_ml"] = to_float(pack["modelo"].predict(
                safe_X(pack["features"]))[0], LEAGUE_RUNS)
        except Exception:
            pass
    return out


def qualidade(home_lu, away_lu, hp, ap, hbull, abull, park_r, park_h, ml_ok, fonte_lu):
    checks = []
    def add(name, ok, w=1):
        for _ in range(int(w)): checks.append((name, bool(ok)))

    add("lineup_home",          home_lu is not None and not home_lu.empty, 2)
    add("lineup_away",          away_lu is not None and not away_lu.empty, 2)
    add("lineup_oficial",       fonte_lu == "oficial", 2)
    add("pitcher_home_statcast",hp.get("pitches",0) >= 100, 3)
    add("pitcher_away_statcast",ap.get("pitches",0) >= 100, 3)
    add("pitcher_home_hand",    hp.get("p_hand") in ["L","R"], 1)
    add("pitcher_away_hand",    ap.get("p_hand") in ["L","R"], 1)
    add("bullpen_home_real",    hbull.get("fonte","neutro") != "neutro", 2)
    add("bullpen_away_real",    abull.get("fonte","neutro") != "neutro", 2)
    add("park_factor_real",     abs(to_float(park_r,1)-1)>0.001 or abs(to_float(park_h,1)-1)>0.001, 1)
    add("modelo_ml",            ml_ok, 3)

    total = len(checks); reais = sum(1 for _,ok in checks if ok)
    pct = reais/total if total else 0
    if pct >= 0.70:   q = "FORTE"
    elif pct >= 0.40: q = "MÉDIA"
    elif pct >= 0.20: q = "FRACA"
    else:             q = "INSUFICIENTE"

    motivos = [n for n,ok in checks if not ok]
    return {"metricas_reais":reais,"metricas_neutras":total-reais,
            "percentual_dados_reais":pct,"qualidade_dados":q,
            "recomendacao":("OK" if q=="FORTE" else "USAR COM CAUTELA" if q=="MÉDIA"
                           else "BAIXA CONFIABILIDADE" if q=="FRACA" else "NÃO RECOMENDAR"),
            "motivos_neutros":"; ".join(motivos[:12])}


# ══════════════════════════════════════════════════════════════════
# Análise de um jogo
# ══════════════════════════════════════════════════════════════════

def analyze_game(row, df_stat, bullpen_df, park_df, weather_df,
                 simulations, usar_roster, usar_ml, bloquear_insuficiente,
                 odds_home=None, odds_away=None, ou_line=8.5,
                 public_pct_home=None, money_pct_home=None,
                 open_line_home=None):
    game_pk = int(row["game_pk"])
    feed = fetch_feed(game_pk)

    # Lineup
    home_lu = extract_lineup(feed, "home")
    away_lu = extract_lineup(feed, "away")
    fonte_lu = "oficial"
    if home_lu.empty and usar_roster:
        home_lu = fetch_roster(row["home_team_id"]); fonte_lu = "roster"
    if away_lu.empty and usar_roster:
        away_lu = fetch_roster(row["away_team_id"]); fonte_lu = "roster"

    # Matchups
    home_vs_away, away_pitcher_prof, _ = lineup_matchup(df_stat, home_lu, row.get("away_probable_pitcher_id"))
    away_vs_home, home_pitcher_prof, _ = lineup_matchup(df_stat, away_lu, row.get("home_probable_pitcher_id"))

    # Bullpen
    hbull = get_bullpen(bullpen_df, row["home_team"], row["home_abbr"])
    abull = get_bullpen(bullpen_df, row["away_team"], row["away_abbr"])

    # Park
    venue = row.get("venue","")
    park_r = get_park_factor(venue)
    park_h = park_r

    # Clima
    temp_f, wind_mph = weather_for(weather_df, venue)
    wf = weather_factor(temp_f, wind_mph)

    # Bateria stats dict para Monte Carlo / OU
    def bat_stats(lu):
        if lu is None or lu.empty:
            return {"rpg":LEAGUE_RUNS,"obp":0.320,"slg":0.400,"ops":0.720,"ra":LEAGUE_RUNS,"kpct":22.4}
        woba = lu.get("xwoba_vs_hand", lu.get("woba_vs_hand", pd.Series([0.320]))).mean()
        iso  = lu.get("iso", pd.Series([0.160])).mean()
        return {"rpg":LEAGUE_RUNS*(1+(to_float(woba,0.320)-0.320)*3),
                "obp":to_float(woba,0.320)*0.85,
                "slg":to_float(woba,0.320)*1.15+to_float(iso,0.160),
                "ops":to_float(woba,0.320)*2.0+to_float(iso,0.160),
                "ra":LEAGUE_RUNS,"kpct":lu.get("k_pct", pd.Series([22.4])).mean()*100}

    def sp_dict(prof, row_col):
        return {"era":prof.get("era_proxy",4.20),"fip":prof.get("fip_proxy",4.20),
                "xfip":prof.get("fip_proxy",4.20),"whip":1.30,
                "ip":prof.get("pitches",0)/5 if prof.get("pitches",0)>0 else 0,
                "k9":prof.get("k9",8.8),"name":row.get(row_col,"")}

    home_sp = sp_dict(home_pitcher_prof, "home_probable_pitcher")
    away_sp = sp_dict(away_pitcher_prof, "away_probable_pitcher")
    home_bat = bat_stats(home_vs_away)
    away_bat = bat_stats(away_vs_home)

    # Monte Carlo
    mc = mc_analisar(home_sp, away_sp, home_bat, away_bat, hbull, abull,
                     venue, ou_line=ou_line, n=simulations)

    # OU model
    ou = analyze_totals(home_sp, away_sp, home_bat, away_bat, hbull, abull, venue, ou_line)

    # K's
    ks = analyze_game_ks(home_sp, away_sp, home_bat, away_bat)

    # ML
    estado = load_estado()
    models = load_models()
    Xml = build_ml_features(row, home_pitcher_prof, away_pitcher_prof, hbull, abull, park_r, park_h, estado)
    ml  = predict_ml(models, Xml) if usar_ml else {"prob_mandante_ml":np.nan,"corridas_mandante_ml":np.nan,"corridas_visitante_ml":np.nan,"ml_disponivel":False}

    # Prob final
    stat_home = to_float(mc.get("prob_home_final",50), 50) / 100
    if ml["ml_disponivel"]:
        prob_home = min(max(0.55*stat_home + 0.45*ml["prob_mandante_ml"], 0.05), 0.95)
    else:
        prob_home = min(max(stat_home, 0.05), 0.95)

    # Corridas finais
    h_runs = to_float(ou.get("proj_home"), LEAGUE_RUNS)
    a_runs = to_float(ou.get("proj_away"), LEAGUE_RUNS)
    if not np.isnan(to_float(ml.get("corridas_mandante_ml"),np.nan)):
        h_runs = 0.65*h_runs + 0.35*ml["corridas_mandante_ml"]
    if not np.isnan(to_float(ml.get("corridas_visitante_ml"),np.nan)):
        a_runs = 0.65*a_runs + 0.35*ml["corridas_visitante_ml"]
    h_runs *= wf; a_runs *= wf

    # EV + Kelly + Sharp
    ev_res = full_game_ev(
        prob_home_model=prob_home, prob_away_model=1-prob_home,
        odds_home_american=odds_home, odds_away_american=odds_away,
        ou_prob_over=ou.get("prob_over"), ou_prob_under=ou.get("prob_under"),
        ou_line=ou_line,
        open_line_home=open_line_home,
        current_line_home=odds_home,
        public_pct_home=public_pct_home, money_pct_home=money_pct_home,
    )

    # Qualidade
    qi = qualidade(home_lu, away_lu, home_pitcher_prof, away_pitcher_prof,
                   hbull, abull, park_r, park_h, ml["ml_disponivel"], fonte_lu)

    palpite = row.get("home_team") if prob_home >= 0.5 else row.get("away_team")
    if bloquear_insuficiente and qi["qualidade_dados"] == "INSUFICIENTE":
        palpite = "SEM PALPITE - DADOS INSUFICIENTES"

    return {
        "game_pk":game_pk,"status":row.get("status"),
        "venue":venue,"away_team":row.get("away_team"),"home_team":row.get("home_team"),
        "away_probable_pitcher":row.get("away_probable_pitcher"),
        "home_probable_pitcher":row.get("home_probable_pitcher"),
        "away_pitcher_hand":away_pitcher_prof.get("p_hand"),
        "home_pitcher_hand":home_pitcher_prof.get("p_hand"),
        # Probabilidades
        "prob_mandante_mc":     to_float(mc.get("prob_home_final"),50)/100,
        "prob_mandante_ml":     ml["prob_mandante_ml"],
        "prob_mandante_final":  prob_home,
        "prob_visitante_final": 1-prob_home,
        # Corridas
        "corridas_esperadas_mandante_final":  h_runs,
        "corridas_esperadas_visitante_final": a_runs,
        "total_corridas_esperado_final":      h_runs+a_runs,
        "corridas_esperadas_mandante_estat":  to_float(ou.get("proj_home"),LEAGUE_RUNS),
        "corridas_esperadas_visitante_estat": to_float(ou.get("proj_away"),LEAGUE_RUNS),
        "ou_direction": ou.get("direction"),"ou_linha": ou.get("ou_line"),
        "ou_edge_pct":  ou.get("edge_pct"),
        # K's
        "k_esperados_pitcher_mandante":  ks["home_pitcher"]["proj_ks"],
        "k_esperados_pitcher_visitante": ks["away_pitcher"]["proj_ks"],
        "k_grade_mandante":  ks["home_pitcher"]["grade"],
        "k_grade_visitante": ks["away_pitcher"]["grade"],
        # EV
        "ev_home_pct":  ev_res.get("ml_home",{}).get("ev_pct",""),
        "ev_away_pct":  ev_res.get("ml_away",{}).get("ev_pct",""),
        "ev_over_pct":  ev_res.get("ou_over",{}).get("ev_pct",""),
        "kelly_home":   ev_res.get("ml_home",{}).get("kelly_stake_pct",""),
        "kelly_away":   ev_res.get("ml_away",{}).get("kelly_stake_pct",""),
        # Sharp
        "sharp_nivel":  ev_res.get("sharp",{}).get("sharp_nivel","NEUTRO"),
        "sharp_signals":"; ".join(ev_res.get("sharp",{}).get("signals",[])),
        "sharp_notes":  "; ".join(ev_res.get("sharp",{}).get("notes",[])),
        # Palpite
        "palpite_vencedor": palpite,
        "confianca": abs(prob_home-0.5)*2,
        # Pitcher stats
        "home_pitcher_fip": home_pitcher_prof.get("fip_proxy",4.20),
        "away_pitcher_fip": away_pitcher_prof.get("fip_proxy",4.20),
        "home_pitcher_swstr": home_pitcher_prof.get("swstr_pct",0.110),
        "away_pitcher_swstr": away_pitcher_prof.get("swstr_pct",0.110),
        "home_bullpen_era": hbull.get("bullpen_era",4.20),
        "away_bullpen_era": abull.get("bullpen_era",4.20),
        "park_runs_factor": park_r,"weather_factor": wf,
        "temp_f": temp_f,"wind_mph": wind_mph,
        "ml_disponivel": ml["ml_disponivel"],
        "fonte_lineup": fonte_lu,
        **qi,
        "_ks":ks,"_ev":ev_res,"_mc":mc,"_ou":ou,
    }, {"home_lineup":home_vs_away,"away_lineup":away_vs_home,"features_ml":Xml}


# ══════════════════════════════════════════════════════════════════
# Streamlit UI
# ══════════════════════════════════════════════════════════════════

st.set_page_config(page_title="MLB Fusion v3", page_icon="⚾", layout="wide")
st.title("⚾ MLB Fusion v3 — Sharp + EV + Kelly + Monte Carlo + ML")

models = load_models()
ml_ok  = models.get("vencedor") is not None
if ml_ok:
    st.success("Modelo ML encontrado. Dashboard combinando ML + estatístico + EV + Kelly.")
else:
    st.warning("Modelo ML não encontrado. Rode: python mlb_treinar_modelos.py treinar --inicio 2023-03-30 --fim 2026-05-01")

tabs = st.tabs(["📅 Analisar hoje","📋 Palpites","🏃 Corridas","⚡ EV & Sharp",
                "🎯 Parlays","🔬 Matchups","📊 Features ML","ℹ Como treinar"])

with tabs[0]:
    c1,c2,c3 = st.columns(3)
    with c1: game_date   = st.date_input("Data", value=date.today())
    with c2: janela      = st.selectbox("Janela Statcast (dias)", [15,30,45,60,90], index=2)
    with c3: simulations = st.number_input("Simulações MC", 1000,50000,10000,1000)

    c4,c5,c6,c7 = st.columns(4)
    with c4: usar_roster       = st.checkbox("Roster fallback", True, key="rost")
    with c5: usar_ml           = st.checkbox("Usar ML", True, key="useml")
    with c6: bloquear_insuf    = st.checkbox("Bloquear INSUFICIENTE", True, key="blk")
    with c7: auto_dados        = st.checkbox("Dados automáticos", True, key="auto")

    st.markdown("#### Odds do mercado (opcional — ativa EV e Sharp)")
    oc1,oc2,oc3,oc4 = st.columns(4)
    with oc1: ou_line         = st.number_input("Linha O/U", value=8.5, step=0.5)
    with oc2: odds_home_input = st.text_input("Odds mandante (ex: -150)", value="")
    with oc3: odds_away_input = st.text_input("Odds visitante (ex: +130)", value="")
    with oc4: open_line_input = st.text_input("Linha abertura mandante (ex: -140)", value="")

    st.markdown("#### Sharp money (opcional)")
    sc1,sc2 = st.columns(2)
    with sc1: pub_pct  = st.number_input("% tickets mandante", 0.0,100.0,50.0,1.0)
    with sc2: mon_pct  = st.number_input("% dinheiro mandante", 0.0,100.0,50.0,1.0)

    def parse_odds(s):
        try: return int(s.strip()) if s.strip() else None
        except Exception: return None

    odds_h  = parse_odds(odds_home_input)
    odds_a  = parse_odds(odds_away_input)
    open_ln = parse_odds(open_line_input)
    pub_v   = pub_pct  if pub_pct  != 50 else None
    mon_v   = mon_pct  if mon_pct  != 50 else None

    if st.button("🚀 Buscar e analisar jogos", type="primary"):
        sel_date  = game_date.strftime("%Y-%m-%d")
        schedule  = fetch_schedule(sel_date)
        if schedule.empty:
            st.warning("Nenhum jogo encontrado."); st.stop()
        st.success(f"{len(schedule)} jogos encontrados")
        st.dataframe(schedule[["away_team","home_team","venue",
                                "away_probable_pitcher","home_probable_pitcher","status"]],
                     use_container_width=True)

        start_dt = (game_date - timedelta(days=int(janela))).strftime("%Y-%m-%d")
        with st.spinner(f"Baixando Statcast {start_dt} → {sel_date}..."):
            raw = load_statcast(start_dt, sel_date)
            df_stat = prepare_statcast(raw)

        if df_stat.empty:
            st.error("Statcast vazio — tente aumentar a janela."); st.stop()
        st.info(f"Statcast: {len(df_stat):,} arremessos")

        weather_df = pd.DataFrame()
        bullpen_df = pd.DataFrame()
        if auto_dados:
            with st.spinner("Gerando bullpen automático e clima..."):
                bullpen_df = auto_bullpen(df_stat, schedule)
                weather_df = get_weather(sel_date, schedule["venue"].dropna().unique().tolist())
            st.success("Dados automáticos prontos.")

        resultados = []; all_details = {}
        progress = st.progress(0); status_txt = st.empty()
        rows_list = [r for _, r in schedule.iterrows()]

        def run(row):
            return row, analyze_game(
                row, df_stat, bullpen_df, pd.DataFrame(), weather_df,
                simulations, usar_roster, usar_ml, bloquear_insuf,
                odds_h, odds_a, ou_line, pub_v, mon_v, open_ln,
            )

        with ThreadPoolExecutor(max_workers=min(6,len(rows_list))) as ex:
            futs = {ex.submit(run, r): r for r in rows_list}
            done = {"n":0}
            for fut in as_completed(futs):
                done["n"] += 1
                try:
                    row, (res, det) = fut.result()
                    resultados.append(res); all_details[str(row["game_pk"])] = det
                except Exception as e:
                    r = futs[fut]
                    st.warning(f"{r.get('away_team')} x {r.get('home_team')}: {e}")
                progress.progress(done["n"]/max(len(rows_list),1))
                status_txt.caption(f"Analisado {done['n']}/{len(rows_list)}")

        status_txt.empty()
        if not resultados:
            st.error("Nenhum jogo analisado."); st.stop()

        res_df = pd.DataFrame(resultados).sort_values("confianca", ascending=False)
        # Remove colunas internas para exibição
        display_df = res_df.drop(columns=[c for c in ["_ks","_ev","_mc","_ou"] if c in res_df.columns], errors="ignore")

        st.session_state["res_df"]  = res_df
        st.session_state["details"] = all_details
        st.session_state["sel_date"]= sel_date

        # Cards
        total = len(res_df)
        forte = int((res_df.get("qualidade_dados","") == "FORTE").sum())
        media = int((res_df.get("qualidade_dados","") == "MÉDIA").sum())
        ml_ct = int(res_df.get("ml_disponivel", pd.Series([False])).sum())
        sharp_ct = int((res_df.get("sharp_nivel","") != "NEUTRO").sum())

        m1,m2,m3,m4,m5 = st.columns(5)
        m1.metric("Jogos",total); m2.metric("Qualidade FORTE",forte)
        m3.metric("Qualidade MÉDIA",media); m4.metric("ML ativo",ml_ct)
        m5.metric("Sharp signals",sharp_ct)

        # Gráfico confiança
        chart_df = display_df.copy()
        chart_df["jogo"] = chart_df["away_team"].apply(abrev) + " @ " + chart_df["home_team"].apply(abrev)
        chart_df["prob_palpite"] = chart_df.apply(
            lambda r: r["prob_mandante_final"] if r["prob_mandante_final"] >= 0.5
                      else 1-r["prob_mandante_final"], axis=1)
        bar = alt.Chart(chart_df).mark_bar().encode(
            x=alt.X("prob_palpite:Q",title="Prob. palpite",axis=alt.Axis(format="%")),
            y=alt.Y("jogo:N",sort="-x"),
            color=alt.Color("qualidade_dados:N"),
            tooltip=["jogo","palpite_vencedor",
                     alt.Tooltip("prob_palpite:Q",format=".1%"),
                     alt.Tooltip("confianca:Q",format=".1%"),
                     "qualidade_dados","sharp_nivel"]
        ).properties(height=360)
        st.altair_chart(bar, use_container_width=True)

        st.subheader("Tabela completa")
        fmt_cols = {c:"{:.1%}" for c in ["prob_mandante_final","prob_visitante_final",
                                           "prob_mandante_ml","confianca","percentual_dados_reais"]}
        fmt_cols.update({c:"{:.2f}" for c in ["corridas_esperadas_mandante_final",
                                                "corridas_esperadas_visitante_final",
                                                "total_corridas_esperado_final"]})
        st.dataframe(display_df.style.format(fmt_cols, na_rep="—"), use_container_width=True)

        c_dl1,c_dl2,c_dl3 = st.columns(3)
        with c_dl1:
            st.download_button("⬇ CSV completo", display_df.to_csv(index=False).encode("utf-8-sig"),
                               f"mlb_fusion_{sel_date}.csv","text/csv",key="dl_csv_full")
        with c_dl2:
            st.download_button("⬇ Excel", to_excel(display_df),
                               f"mlb_fusion_{sel_date}.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",key="dl_xlsx")


with tabs[1]:  # Palpites
    st.subheader("📋 Relatório de palpites")
    if "res_df" not in st.session_state:
        st.info("Rode a análise primeiro.")
    else:
        res_df   = st.session_state["res_df"]
        sel_date = st.session_state["sel_date"]
        st.markdown(relatorio_palpites_md(res_df, sel_date))
        c1,c2 = st.columns(2)
        with c1: st.download_button("⬇ TXT palpites", relatorio_palpites_txt(res_df,sel_date),
                                    f"palpites_{sel_date}.txt","text/plain",key="dl_pal_txt")
        with c2: st.download_button("⬇ CSV palpites", resumo_csv(res_df,sel_date),
                                    f"palpites_{sel_date}.csv","text/csv",key="dl_pal_csv")


with tabs[2]:  # Corridas
    st.subheader("🏃 Corridas esperadas")
    if "res_df" not in st.session_state:
        st.info("Rode a análise primeiro.")
    else:
        res_df   = st.session_state["res_df"]
        sel_date = st.session_state["sel_date"]
        st.markdown(relatorio_corridas_md(res_df, sel_date))
        c1,c2 = st.columns(2)
        with c1: st.download_button("⬇ TXT corridas", relatorio_corridas_txt(res_df,sel_date),
                                    f"corridas_{sel_date}.txt","text/plain",key="dl_cor_txt")
        with c2: st.download_button("⬇ CSV corridas", corridas_csv(res_df,sel_date),
                                    f"corridas_{sel_date}.csv","text/csv",key="dl_cor_csv")


with tabs[3]:  # EV & Sharp
    st.subheader("⚡ Expected Value & Sharp Money")
    if "res_df" not in st.session_state:
        st.info("Rode a análise primeiro.")
    else:
        res_df = st.session_state["res_df"]
        ev_cols = [c for c in ["away_team","home_team","palpite_vencedor",
                                "prob_mandante_final","ev_home_pct","ev_away_pct",
                                "ev_over_pct","kelly_home","kelly_away",
                                "sharp_nivel","sharp_signals","sharp_notes",
                                "qualidade_dados"] if c in res_df.columns]
        st.dataframe(res_df[ev_cols].style.format({
            "prob_mandante_final":"{:.1%}","ev_home_pct":"{:.2f}",
            "ev_away_pct":"{:.2f}","ev_over_pct":"{:.2f}",
            "kelly_home":"{:.2f}","kelly_away":"{:.2f}",
        }, na_rep="—"), use_container_width=True)

        # Sharp highlights
        sharp_df = res_df[res_df.get("sharp_nivel","NEUTRO") != "NEUTRO"] if "sharp_nivel" in res_df.columns else pd.DataFrame()
        if not sharp_df.empty:
            st.warning(f"🔴 {len(sharp_df)} jogo(s) com sinal sharp detectado:")
            for _,r in sharp_df.iterrows():
                st.markdown(f"- **{r.get('away_team')} @ {r.get('home_team')}** — {r.get('sharp_nivel')} | {r.get('sharp_notes','')}")


with tabs[4]:  # Parlays
    st.subheader("🎯 Parlays sugeridos")
    if "res_df" not in st.session_state:
        st.info("Rode a análise primeiro.")
    else:
        res_df = st.session_state["res_df"]
        min_ev_parlay = st.slider("EV mínimo por perna (%)", 2.0, 10.0, 3.0, 0.5)

        ml_bets = []
        for _, r in res_df.iterrows():
            if to_float(r.get("ev_home_pct"), 0) >= min_ev_parlay:
                ml_bets.append({
                    "game_pk": r.get("game_pk",0),
                    "match": f"{abrev(r.get('away_team',''))} @ {abrev(r.get('home_team',''))}",
                    "team": r.get("home_team",""), "prob": r.get("prob_mandante_final",0.5),
                    "decimal_odds": 1.909, "american_odds": "-110",
                    "ev_pct": to_float(r.get("ev_home_pct"),0),
                    "confidence": r.get("qualidade_dados","MÉDIA"),
                })
            if to_float(r.get("ev_away_pct"), 0) >= min_ev_parlay:
                ml_bets.append({
                    "game_pk": r.get("game_pk",0),
                    "match": f"{abrev(r.get('away_team',''))} @ {abrev(r.get('home_team',''))}",
                    "team": r.get("away_team",""), "prob": r.get("prob_visitante_final",0.5),
                    "decimal_odds": 1.909, "american_odds": "-110",
                    "ev_pct": to_float(r.get("ev_away_pct"),0),
                    "confidence": r.get("qualidade_dados","MÉDIA"),
                })

        parlays = generate_parlays(ml_bets=ml_bets, min_ev_leg=min_ev_parlay)
        if not parlays:
            st.info("Nenhum parlay com EV+ encontrado. Tente reduzir o EV mínimo ou inserir odds de mercado na aba principal.")
        else:
            for p in parlays:
                emoji = "💎" if p["tier"]=="Diamante" else "🥇" if p["tier"]=="Ouro" else "🥈"
                with st.expander(f"{emoji} {p['tier']} — Odds {p['total_odds']} | EV {p['ev_total']} | {p['payout_1k']}"):
                    for leg in p["legs"]:
                        st.markdown(f"- **{leg['pick']}** ({leg['match']}) — Odds {leg['odds']} | EV +{leg['ev_pct']:.1f}%")
                    st.caption(f"Prob. combinada: {p['prob_combined']:.1f}% | Stake sugerido: {p['stake']}")


with tabs[5]:  # Matchups
    st.subheader("🔬 Matchups detalhados")
    if "res_df" not in st.session_state:
        st.info("Rode a análise primeiro.")
    else:
        res_df  = st.session_state["res_df"]
        details = st.session_state.get("details",{})
        opts = {f"{abrev(r['away_team'])} @ {abrev(r['home_team'])} — {r['game_pk']}": str(r["game_pk"])
                for _,r in res_df.iterrows()}
        sel = st.selectbox("Jogo", list(opts.keys()))
        pk  = opts[sel]
        d   = details.get(pk,{})
        c1,c2 = st.columns(2)
        with c1:
            st.markdown("**Mandante atacando**")
            st.dataframe(d.get("home_lineup", pd.DataFrame()), use_container_width=True)
        with c2:
            st.markdown("**Visitante atacando**")
            st.dataframe(d.get("away_lineup", pd.DataFrame()), use_container_width=True)


with tabs[6]:  # Features ML
    st.subheader("📊 Features ML por jogo")
    if "res_df" not in st.session_state:
        st.info("Rode a análise primeiro.")
    else:
        res_df  = st.session_state["res_df"]
        details = st.session_state.get("details",{})
        opts = {f"{abrev(r['away_team'])} @ {abrev(r['home_team'])}": str(r["game_pk"])
                for _,r in res_df.iterrows()}
        sel = st.selectbox("Jogo", list(opts.keys()), key="feat_sel")
        pk  = opts[sel]
        d   = details.get(pk,{})
        st.dataframe(d.get("features_ml", pd.DataFrame()), use_container_width=True)


with tabs[7]:  # Como treinar
    st.markdown("""
## Como treinar o modelo ML

```bash
python mlb_treinar_modelos.py treinar --inicio 2023-03-30 --fim 2026-05-01
```

Saídas geradas:
```
dados/historico_jogos.csv
dados/dataset_ml_mlb.csv
dados/estado_times_mlb.csv
modelos/modelo_vencedor.joblib      ← GradientBoosting calibrado
modelos/modelo_corridas_home.joblib ← RandomForest regressor
modelos/modelo_corridas_away.joblib ← RandomForest regressor
```

## Como abrir o dashboard

```bash
streamlit run app_dashboard.py
```

## Estrutura do projeto

```
mlb_fusion/
├── mlb_treinar_modelos.py
├── app_dashboard.py
└── modules/
    ├── utils.py        helpers seguros, park factors, constantes
    ├── statcast.py     Statcast pitch a pitch, matchup, bullpen auto
    ├── monte_carlo.py  Poisson + Dixon-Coles + Pythagorean
    ├── ou_ks.py        Over/Under xFIP e modelo de K's
    ├── ev_kelly.py     EV, Kelly fracionado, Sharp money, RLM
    ├── parlays.py      Bilhetes Diamante / Ouro / Prata
    └── relatorios.py   TXT, CSV, XLSX
```

## Ativando EV e Sharp money

Preencha na aba "Analisar hoje":
- **Linha O/U** — padrão 8.5
- **Odds mandante/visitante** — formato americano (-150, +130)
- **Linha de abertura** — para detectar steam move
- **% tickets e dinheiro** — para detectar RLM e consenso sharp
""")
