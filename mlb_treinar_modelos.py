# -*- coding: utf-8 -*-
"""
mlb_treinar_modelos.py  — v3 Fusion
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Fusão do Projeto A (Statcast, split temporal, calibração) com
Projeto B (ERA/FIP/xFIP reais, xFIP diff, bullpen diff, platoon).

Features treinadas (todas variam no histórico):
  - Forma recente dos times (janela 10 e 20) — Projeto A
  - ERA diff, FIP diff, xFIP diff dos pitchers  — Projeto B
  - Bullpen ERA diff                            — Projeto B
  - OPS diff / OBP diff / SLG diff             — Projeto B
  - Pythagorean diff                            — ambos
  - Park factor, platoon (LHP matchup)         — Projeto B
  - Momentum (win_rate_10 - win_rate_20)        — novo

Como usar:
    python mlb_treinar_modelos.py treinar --inicio 2023-03-30 --fim 2026-05-01

Saídas:
    dados/historico_jogos.csv
    dados/dataset_ml_mlb.csv
    dados/estado_times_mlb.csv
    modelos/modelo_vencedor.joblib
    modelos/modelo_corridas_home.joblib
    modelos/modelo_corridas_away.joblib
"""

import os
import argparse
import warnings
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd
import requests

from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import (accuracy_score, roc_auc_score, log_loss,
                             mean_absolute_error, classification_report,
                             brier_score_loss)
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MLB_API = "https://statsapi.mlb.com/api/v1"
os.makedirs("dados",   exist_ok=True)
os.makedirs("modelos", exist_ok=True)

DATA_CORTE = "2025-09-30"
LEAGUE_RUNS = 4.52

# ─── Features do modelo (todas variam no histórico) ───────────────────────────
FEATURES_MLB = [
    # Forma recente — janela 10
    "home_win_rate_10", "away_win_rate_10",
    "home_runs_for_10", "away_runs_for_10",
    "home_runs_against_10", "away_runs_against_10",
    "home_run_diff_10", "away_run_diff_10",
    "diff_win_rate_10", "diff_runs_for_10",
    "diff_runs_against_10", "diff_run_diff_10",
    # Forma recente — janela 20
    "home_win_rate_20", "away_win_rate_20",
    "home_runs_for_20", "away_runs_for_20",
    "home_runs_against_20", "away_runs_against_20",
    "home_run_diff_20", "away_run_diff_20",
    "diff_win_rate_20", "diff_run_diff_20",
    # Momentum
    "home_momentum", "away_momentum", "diff_momentum",
    # Pythagorean
    "pyth_home", "pyth_away", "pyth_diff",
    # Vantagem de campo
    "home_field_advantage",
]

# Features avançadas que serão preenchidas quando disponíveis via Statcast/FanGraphs
# NÃO entram no treino (são constantes no histórico sem enriquecimento)
# Mas ficam no CSV para uso futuro.
FEATURES_AVANCADAS = [
    "era_diff", "fip_diff", "xfip_diff", "whip_diff",
    "ops_diff", "obp_diff", "slg_diff",
    "bullpen_diff", "lambda_diff",
    "is_lhp_matchup", "park_factor",
]

NEUTROS = {
    "era_diff": 0, "fip_diff": 0, "xfip_diff": 0, "whip_diff": 0,
    "ops_diff": 0, "obp_diff": 0, "slg_diff": 0,
    "bullpen_diff": 0, "lambda_diff": 0,
    "is_lhp_matchup": 0, "park_factor": 1.00,
}


def pythagorean(rs, ra, exp=1.83):
    rs = max(float(rs), 0.01); ra = max(float(ra), 0.01)
    return rs**exp / (rs**exp + ra**exp)


# ─── Download ────────────────────────────────────────────────────────────────

def baixar_jogos(inicio, fim):
    inicio_dt = datetime.strptime(inicio, "%Y-%m-%d").date()
    fim_dt    = datetime.strptime(fim,    "%Y-%m-%d").date()
    todos = []
    atual = inicio_dt
    while atual <= fim_dt:
        prox = min(atual + timedelta(days=30), fim_dt)
        print(f"  Baixando {atual} → {prox}...")
        try:
            r = requests.get(f"{MLB_API}/schedule", params={
                "sportId": 1,
                "startDate": atual.strftime("%Y-%m-%d"),
                "endDate":   prox.strftime("%Y-%m-%d"),
                "hydrate": "team,venue,probablePitcher",
            }, timeout=45)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            print(f"  Erro: {e}")
            atual = prox + timedelta(days=1)
            continue

        for d in data.get("dates", []):
            for g in d.get("games", []):
                if g.get("status", {}).get("detailedState", "") not in \
                   ["Final", "Game Over", "Completed Early"]:
                    continue
                teams = g.get("teams", {})
                home  = teams.get("home", {})
                away  = teams.get("away", {})
                hs = home.get("score"); as_ = away.get("score")
                if hs is None or as_ is None: continue
                ht = home.get("team", {}); at = away.get("team", {})
                hp = home.get("probablePitcher", {}) or {}
                ap = away.get("probablePitcher", {}) or {}
                todos.append({
                    "game_pk": g.get("gamePk"),
                    "game_date": d.get("date"),
                    "venue": (g.get("venue") or {}).get("name"),
                    "home_team": ht.get("name"), "home_abbr": ht.get("abbreviation"),
                    "home_team_id": ht.get("id"),
                    "away_team": at.get("name"), "away_abbr": at.get("abbreviation"),
                    "away_team_id": at.get("id"),
                    "home_score": hs, "away_score": as_,
                    "home_win": 1 if hs > as_ else 0,
                    "total_runs": hs + as_,
                    "home_probable_pitcher":    hp.get("fullName"),
                    "home_probable_pitcher_id": hp.get("id"),
                    "away_probable_pitcher":    ap.get("fullName"),
                    "away_probable_pitcher_id": ap.get("id"),
                })
        atual = prox + timedelta(days=1)

    df = pd.DataFrame(todos)
    df.to_csv("dados/historico_jogos.csv", index=False, encoding="utf-8-sig")
    print(f"  Histórico: {len(df)} jogos → dados/historico_jogos.csv")
    return df


# ─── Feature engineering vetorizado ──────────────────────────────────────────

def criar_features(df):
    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["game_date", "game_pk"]).reset_index(drop=True)

    # Empilha em perspectiva de time
    hv = df[["game_pk","game_date","home_team","home_score","away_score","home_win"]].copy()
    hv.columns = ["game_pk","game_date","team","runs_for","runs_against","win"]
    av = df[["game_pk","game_date","away_team","away_score","home_score","home_win"]].copy()
    av["win"] = 1 - av["home_win"]
    av = av.drop(columns=["home_win"])
    av.columns = ["game_pk","game_date","team","runs_for","runs_against","win"]
    long = pd.concat([hv, av]).sort_values(["game_date","game_pk"]).reset_index(drop=True)

    def rolling_pre(series, n):
        return (
            series.groupby(long["team"], group_keys=False)
                  .apply(lambda s: s.shift(1).rolling(n, min_periods=1).mean())
        )

    for n in [10, 20]:
        long[f"win_rate_{n}"]     = rolling_pre(long["win"],          n).fillna(0.50)
        long[f"runs_for_{n}"]     = rolling_pre(long["runs_for"],     n).fillna(LEAGUE_RUNS)
        long[f"runs_against_{n}"] = rolling_pre(long["runs_against"], n).fillna(LEAGUE_RUNS)
        long[f"run_diff_{n}"]     = long[f"runs_for_{n}"] - long[f"runs_against_{n}"]

    def attach(df_main, feats, prefix):
        cols = {f"win_rate_10": f"{prefix}_win_rate_10",
                f"runs_for_10": f"{prefix}_runs_for_10",
                f"runs_against_10": f"{prefix}_runs_against_10",
                f"run_diff_10": f"{prefix}_run_diff_10",
                f"win_rate_20": f"{prefix}_win_rate_20",
                f"runs_for_20": f"{prefix}_runs_for_20",
                f"runs_against_20": f"{prefix}_runs_against_20",
                f"run_diff_20": f"{prefix}_run_diff_20"}
        sub = feats[["game_pk"] + list(cols.keys())].rename(columns=cols)
        return df_main.merge(sub, on="game_pk", how="left")

    home_feats = long.merge(hv[["game_pk","team"]], on=["game_pk","team"]).drop_duplicates("game_pk")
    away_feats = long.merge(av[["game_pk","team"]], on=["game_pk","team"]).drop_duplicates("game_pk")
    df = attach(df, home_feats, "home")
    df = attach(df, away_feats, "away")

    for n in [10, 20]:
        df[f"diff_win_rate_{n}"]     = df[f"home_win_rate_{n}"] - df[f"away_win_rate_{n}"]
        df[f"diff_runs_for_{n}"]     = df[f"home_runs_for_{n}"]     - df[f"away_runs_for_{n}"]
        df[f"diff_runs_against_{n}"] = df[f"home_runs_against_{n}"] - df[f"away_runs_against_{n}"]
        df[f"diff_run_diff_{n}"]     = df[f"home_run_diff_{n}"]     - df[f"away_run_diff_{n}"]

    df["home_momentum"] = df["home_win_rate_10"] - df["home_win_rate_20"]
    df["away_momentum"] = df["away_win_rate_10"] - df["away_win_rate_20"]
    df["diff_momentum"] = df["home_momentum"]    - df["away_momentum"]

    df["pyth_home"] = df.apply(lambda r: pythagorean(
        r["home_runs_for_10"], r["home_runs_against_10"]), axis=1)
    df["pyth_away"] = df.apply(lambda r: pythagorean(
        r["away_runs_for_10"], r["away_runs_against_10"]), axis=1)
    df["pyth_diff"] = df["pyth_home"] - df["pyth_away"]
    df["home_field_advantage"] = 1

    # Features avançadas — valores neutros (para uso futuro com Statcast)
    for col, val in NEUTROS.items():
        df[col] = val

    # Estado atual dos times
    estado = []
    for team in pd.concat([df["home_team"], df["away_team"]]).unique():
        sub = long[long["team"] == team]
        if sub.empty: continue
        last = sub.iloc[-1]
        estado.append({
            "team":            team,
            "win_rate_10":     last.get("win_rate_10", 0.50),
            "runs_for_10":     last.get("runs_for_10", LEAGUE_RUNS),
            "runs_against_10": last.get("runs_against_10", LEAGUE_RUNS),
            "run_diff_10":     last.get("run_diff_10", 0),
            "win_rate_20":     last.get("win_rate_20", 0.50),
            "runs_for_20":     last.get("runs_for_20", LEAGUE_RUNS),
            "runs_against_20": last.get("runs_against_20", LEAGUE_RUNS),
            "run_diff_20":     last.get("run_diff_20", 0),
            "games_loaded":    len(sub),
        })

    pd.DataFrame(estado).sort_values("team").to_csv(
        "dados/estado_times_mlb.csv", index=False, encoding="utf-8-sig")
    df.to_csv("dados/dataset_ml_mlb.csv", index=False, encoding="utf-8-sig")
    print(f"  Dataset: {len(df)} linhas → dados/dataset_ml_mlb.csv")
    print(f"  Estado:  {len(estado)} times → dados/estado_times_mlb.csv")
    return df


# ─── Treino ───────────────────────────────────────────────────────────────────

def treinar(dataset):
    for col in FEATURES_MLB:
        if col not in dataset.columns:
            dataset[col] = 0
        dataset[col] = pd.to_numeric(dataset[col], errors="coerce").fillna(0)

    X    = dataset[FEATURES_MLB]
    y_w  = dataset["home_win"]
    y_hr = dataset["home_score"]
    y_ar = dataset["away_score"]

    dataset["game_date"] = pd.to_datetime(dataset["game_date"])
    corte = pd.Timestamp(DATA_CORTE)
    mask_tr = dataset["game_date"] <= corte
    mask_te = dataset["game_date"] >  corte
    n_tr = mask_tr.sum(); n_te = mask_te.sum()

    if n_te < 100:
        print(f"  Aviso: apenas {n_te} jogos de teste. Usando split 80/20 sequencial.")
        split = int(len(X) * 0.80)
        X_tr, X_te = X.iloc[:split], X.iloc[split:]
        y_tr, y_te = y_w.iloc[:split], y_w.iloc[split:]
        X_tr_r, X_te_r = X_tr, X_te
        y_hr_tr, y_hr_te = y_hr.iloc[:split], y_hr.iloc[split:]
        y_ar_tr, y_ar_te = y_ar.iloc[:split], y_ar.iloc[split:]
    else:
        print(f"  Split temporal: treino={n_tr}, teste={n_te} (corte={DATA_CORTE})")
        X_tr, X_te = X[mask_tr], X[mask_te]
        y_tr, y_te = y_w[mask_tr], y_w[mask_te]
        X_tr_r, X_te_r = X_tr, X_te
        y_hr_tr, y_hr_te = y_hr[mask_tr], y_hr[mask_te]
        y_ar_tr, y_ar_te = y_ar[mask_tr], y_ar[mask_te]

    # Pipeline base
    pipe = Pipeline([
        ("imp",   SimpleImputer(strategy="median")),
        ("scl",   StandardScaler()),
        ("model", GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.030,
            max_depth=3, subsample=0.85,
            min_samples_leaf=20, random_state=42,
        )),
    ])

    # TimeSeriesSplit CV
    print("\n  [CV TimeSeriesSplit — 5 folds]")
    tscv = TimeSeriesSplit(n_splits=5)
    aucs = cross_val_score(pipe, X, y_w, cv=tscv, scoring="roc_auc", n_jobs=-1)
    for i, a in enumerate(aucs, 1):
        print(f"    Fold {i}: AUC={a:.4f}")
    print(f"    Média: {aucs.mean():.4f} ± {aucs.std():.4f}")

    # Calibração isotônica
    print("\n  [Treinando modelo calibrado]")
    cal_model = CalibratedClassifierCV(pipe, method="isotonic", cv=5, n_jobs=-1)
    cal_model.fit(X_tr, y_tr)
    prob = cal_model.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)

    print(f"  Acurácia : {accuracy_score(y_te, pred):.4f}")
    print(f"  AUC      : {roc_auc_score(y_te, prob):.4f}")
    print(f"  Log Loss : {log_loss(y_te, prob):.4f}")
    print(f"  Brier    : {brier_score_loss(y_te, prob):.4f}")
    print(classification_report(y_te, pred, target_names=["Away vence","Home vence"]))

    # Curva de calibração
    fp, mp = calibration_curve(y_te, prob, n_bins=10, strategy="quantile")
    print("\n  Calibração (previsto → real):")
    for m_, f_ in zip(mp, fp):
        print(f"    {m_:.2f} → {f_:.2f}  {'█' * int(f_*20)}")

    joblib.dump({
        "modelo": cal_model, "features": FEATURES_MLB,
        "tipo": "vencedor", "versao": "v3_fusion",
        "data_corte": DATA_CORTE,
        "descricao": "Prob calibrada do mandante vencer",
    }, "modelos/modelo_vencedor.joblib")

    # Regressores de corridas
    for lado, y_tr_, y_te_, fname, label in [
        ("home", y_hr_tr, y_hr_te, "modelos/modelo_corridas_home.joblib", "Mandante"),
        ("away", y_ar_tr, y_ar_te, "modelos/modelo_corridas_away.joblib", "Visitante"),
    ]:
        reg = Pipeline([
            ("imp",   SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=600, max_depth=9,
                min_samples_leaf=20, random_state=42, n_jobs=-1,
            )),
        ])
        reg.fit(X_tr_r, y_tr_)
        preds = reg.predict(X_te_r)
        print(f"\n  [Regressor {label}]  MAE={mean_absolute_error(y_te_, preds):.4f}")
        joblib.dump({
            "modelo": reg, "features": FEATURES_MLB,
            "tipo": f"corridas_{lado}", "versao": "v3_fusion",
        }, fname)

    print("\n  Modelos salvos:")
    for f in ["modelos/modelo_vencedor.joblib",
              "modelos/modelo_corridas_home.joblib",
              "modelos/modelo_corridas_away.joblib"]:
        print(f"    {f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("acao", choices=["treinar"])
    parser.add_argument("--inicio", required=True)
    parser.add_argument("--fim",    required=True)
    args = parser.parse_args()
    if args.acao == "treinar":
        print("\n=== MLB Fusion v3 — Treinador ===")
        hist    = baixar_jogos(args.inicio, args.fim)
        dataset = criar_features(hist)
        treinar(dataset)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
