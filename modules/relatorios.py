# -*- coding: utf-8 -*-
"""
modules/relatorios.py
Geração de relatórios: Markdown para Streamlit, TXT alinhado, CSV e XLSX.
"""

import io
import pandas as pd
from modules.utils import to_float, abrev


# ─── Relatório de palpites ────────────────────────────────────────────────────

def relatorio_palpites_md(res_df, game_date):
    linhas = _linhas_palpites(res_df, game_date)
    if not linhas:
        return "Nenhum palpite disponível."
    cab = (
        f"**Palpites — {game_date}**\n\n"
        "| Jogo | Palpite | Probabilidade | Confiança | Qualidade |\n"
        "| ---- | ------: | ------------: | --------: | :-------: |\n"
    )
    corpo = "".join(
        f"| {l['jogo']} | {l['palpite']} | {l['prob']:.2%} | {l['conf']:.2%} | {l['qual']} |\n"
        for l in linhas
    )
    return cab + corpo


def relatorio_palpites_txt(res_df, game_date):
    linhas = _linhas_palpites(res_df, game_date)
    if not linhas:
        return b"Sem palpites."
    cj = max(len("Jogo"), max(len(l["jogo"]) for l in linhas))
    cp = max(len("Palpite"), max(len(l["palpite"]) for l in linhas))
    sep = f"+{'-'*(cj+2)}+{'-'*(cp+2)}+{'-'*15}+{'-'*11}+{'-'*13}+"
    hdr = f"| {'Jogo':<{cj}} | {'Palpite':>{cp}} | {'Probabilidade':>13} | {'Confiança':>9} | {'Qualidade':>11} |"
    rows = [f"PALPITES MLB — {game_date}", "="*len(f"PALPITES MLB — {game_date}"), "", sep, hdr, sep]
    for l in linhas:
        rows.append(f"| {l['jogo']:<{cj}} | {l['palpite']:>{cp}} | {l['prob']:>13.2%} | {l['conf']:>9.2%} | {l['qual']:>11} |")
    rows += [sep, "", f"Total: {len(linhas)} palpites"]
    return "\n".join(rows).encode("utf-8")


def _linhas_palpites(res_df, game_date):
    out = []
    for _, r in res_df.iterrows():
        pal = r.get("palpite_vencedor", "")
        if not isinstance(pal, str) or "SEM PALPITE" in pal:
            continue
        away = r.get("away_team", "")
        home = r.get("home_team", "")
        jogo = f"{abrev(away)} x {abrev(home)}"
        prob_final = to_float(r.get("prob_mandante_final", 0.5), 0.5)
        prob_pal   = prob_final if pal == home else 1 - prob_final
        out.append({
            "jogo": jogo, "palpite": abrev(pal),
            "prob": prob_pal, "conf": to_float(r.get("confianca"), 0),
            "qual": r.get("qualidade_dados", ""),
        })
    return sorted(out, key=lambda x: -x["conf"])


# ─── Relatório de corridas ────────────────────────────────────────────────────

def relatorio_corridas_md(res_df, game_date):
    linhas = _linhas_corridas(res_df)
    if not linhas:
        return "Sem dados de corridas."
    cab = (
        f"**Corridas esperadas — {game_date}**\n\n"
        "| Jogo | Visitante | Mandante | Total | Linha | Lado | Qualidade |\n"
        "| ---- | --------: | -------: | ----: | ----: | :--: | :-------: |\n"
    )
    corpo = "".join(
        f"| {l['jogo']} | {l['ra']:.2f} | {l['rh']:.2f} | **{l['tot']:.2f}** | {l['linha']:.1f} | {l['lado']} | {l['qual']} |\n"
        for l in linhas
    )
    return cab + corpo


def relatorio_corridas_txt(res_df, game_date):
    linhas = _linhas_corridas(res_df)
    if not linhas:
        return b"Sem dados."
    cj = max(len("Jogo"), max(len(l["jogo"]) for l in linhas))
    sep = f"+{'-'*(cj+2)}+{'-'*10}+{'-'*10}+{'-'*8}+{'-'*7}+{'-'*7}+{'-'*13}+"
    hdr = f"| {'Jogo':<{cj}} | {'Visitante':>8} | {'Mandante':>8} | {'Total':>6} | {'Linha':>5} | {'Lado':>5} | {'Qualidade':>11} |"
    rows = [f"CORRIDAS ESPERADAS — {game_date}", "="*len(f"CORRIDAS ESPERADAS — {game_date}"), "", sep, hdr, sep]
    for l in linhas:
        rows.append(f"| {l['jogo']:<{cj}} | {l['ra']:>8.2f} | {l['rh']:>8.2f} | {l['tot']:>6.2f} | {l['linha']:>5.1f} | {l['lado']:>5} | {l['qual']:>11} |")
    rows.append(sep)
    return "\n".join(rows).encode("utf-8")


def _linhas_corridas(res_df):
    out = []
    for _, r in res_df.iterrows():
        if r.get("qualidade_dados") == "INSUFICIENTE":
            continue
        away = r.get("away_team", ""); home = r.get("home_team", "")
        ra  = to_float(r.get("corridas_esperadas_visitante_final"), 4.35)
        rh  = to_float(r.get("corridas_esperadas_mandante_final"),  4.35)
        tot = ra + rh
        linha = round(round(tot * 2) / 2, 1)
        lado  = "OVER" if tot >= linha + 0.25 else "UNDER" if tot <= linha - 0.25 else "PUSH ~"
        out.append({
            "jogo": f"{abrev(away)} x {abrev(home)}",
            "ra": ra, "rh": rh, "tot": tot,
            "linha": linha, "lado": lado,
            "qual": r.get("qualidade_dados", ""),
        })
    return sorted(out, key=lambda x: -x["tot"])


# ─── CSV / XLSX ───────────────────────────────────────────────────────────────

def resumo_csv(res_df, game_date):
    rows = []
    for _, r in res_df.iterrows():
        pal = r.get("palpite_vencedor", "")
        away = r.get("away_team", ""); home = r.get("home_team", "")
        prob_final = to_float(r.get("prob_mandante_final", 0.5), 0.5)
        prob_pal   = prob_final if pal == home else 1 - prob_final
        rows.append({
            "Data": game_date,
            "Jogo": f"{abrev(away)} x {abrev(home)}",
            "Visitante": away, "Mandante": home,
            "Palpite": abrev(pal) if isinstance(pal, str) and "SEM" not in pal else "SEM PALPITE",
            "Probabilidade": f"{prob_pal:.4f}",
            "Confiança": f"{to_float(r.get('confianca'), 0):.4f}",
            "Qualidade": r.get("qualidade_dados", ""),
            "Corridas_visit": f"{to_float(r.get('corridas_esperadas_visitante_final'), 4.35):.2f}",
            "Corridas_mand":  f"{to_float(r.get('corridas_esperadas_mandante_final'),  4.35):.2f}",
            "Total_corridas": f"{to_float(r.get('total_corridas_esperado_final'), 8.70):.2f}",
            "Pitcher_visit":  r.get("away_probable_pitcher", ""),
            "Pitcher_mand":   r.get("home_probable_pitcher", ""),
            "EV_home_pct":    r.get("ev_home_pct", ""),
            "EV_away_pct":    r.get("ev_away_pct", ""),
            "Sharp_nivel":    r.get("sharp_nivel", ""),
        })
    rows.sort(key=lambda x: float(x["Confiança"]), reverse=True)
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")


def corridas_csv(res_df, game_date):
    rows = []
    for _, r in res_df.iterrows():
        if r.get("qualidade_dados") == "INSUFICIENTE":
            continue
        away = r.get("away_team", ""); home = r.get("home_team", "")
        ra  = to_float(r.get("corridas_esperadas_visitante_final"), 4.35)
        rh  = to_float(r.get("corridas_esperadas_mandante_final"),  4.35)
        tot = ra + rh
        linha = round(round(tot * 2) / 2, 1)
        lado  = "OVER" if tot >= linha + 0.25 else "UNDER" if tot <= linha - 0.25 else "PUSH~"
        rows.append({
            "Data": game_date,
            "Jogo": f"{abrev(away)} x {abrev(home)}",
            "Visitante": away, "Mandante": home,
            "Pitcher_visit":  r.get("away_probable_pitcher", ""),
            "Pitcher_mand":   r.get("home_probable_pitcher", ""),
            "Corridas_visit": f"{ra:.4f}",
            "Corridas_mand":  f"{rh:.4f}",
            "Total":          f"{tot:.4f}",
            "Linha_sugerida": f"{linha:.1f}",
            "Lado":           lado,
            "K_pitcher_visit":f"{to_float(r.get('k_esperados_pitcher_visitante'), 0):.2f}",
            "K_pitcher_mand": f"{to_float(r.get('k_esperados_pitcher_mandante'),  0):.2f}",
            "Park_factor":    f"{to_float(r.get('park_runs_factor'), 1):.3f}",
            "Qualidade":      r.get("qualidade_dados", ""),
        })
    rows.sort(key=lambda x: float(x["Total"]), reverse=True)
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")


def to_excel(res_df, extras=None):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        res_df.to_excel(w, index=False, sheet_name="Resumo")
        if extras:
            for name, df in extras.items():
                if df is not None and not df.empty:
                    df.to_excel(w, index=False, sheet_name=name[:31])
    return buf.getvalue()
