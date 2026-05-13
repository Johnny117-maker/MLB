# -*- coding: utf-8 -*-
"""
modules/ev_kelly.py
Expected Value, Kelly Criterion fracionado e detecção de Sharp money.

EV = (prob_modelo × odd_decimal) - 1
Kelly = (b × p - q) / b  — fracionado em 15%

Sharp money:
  - Steam move: linha caiu >= 0.5 pts após abertura
  - Reverse line movement (RLM): público aposta num lado mas linha move pro outro
  - Consenso sharp: >= 60% do dinheiro de apostas profissionais num lado
"""

from modules.utils import to_float, american_to_decimal, decimal_to_american

JUICE = -110   # vig padrão das casas
IMPLIED_PROB_110 = 0.5238   # implied prob de -110


def ev(prob_model, decimal_odds):
    p = to_float(prob_model, 0.5)
    o = to_float(decimal_odds, 1.909)
    return round(p * o - 1, 4)


def ev_pct(prob_model, decimal_odds):
    return round(ev(prob_model, decimal_odds) * 100, 2)


def kelly(prob_model, decimal_odds, fraction=0.15):
    p = to_float(prob_model, 0.5)
    b = to_float(decimal_odds, 1.909) - 1
    if b <= 0: return 0.0
    k = (b * p - (1 - p)) / b
    return round(max(0.0, k * fraction) * 100, 2)


def analyze_bet(
    prob_model,
    american_odds_market=None,
    decimal_odds_market=None,
    label="",
    min_ev=3.0,
):
    if decimal_odds_market is None and american_odds_market is not None:
        decimal_odds_market = american_to_decimal(american_odds_market)
    elif decimal_odds_market is None:
        decimal_odds_market = american_to_decimal(JUICE)

    p   = to_float(prob_model, 0.5)
    ev_ = ev_pct(p, decimal_odds_market)
    k   = kelly(p, decimal_odds_market)
    imp = round(1 / decimal_odds_market * 100, 2)

    edge = ev_
    has_edge = ev_ >= min_ev

    return {
        "label":           label,
        "prob_model_pct":  round(p * 100, 2),
        "implied_prob_pct":imp,
        "edge_pct":        edge,
        "ev_pct":          ev_,
        "kelly_stake_pct": k,
        "decimal_odds":    round(decimal_odds_market, 4),
        "american_odds":   decimal_to_american(decimal_odds_market),
        "has_edge":        has_edge,
        "rating":          _rating(ev_),
    }


def _rating(ev_):
    if ev_ >= 10: return "🔥 Elite"
    if ev_ >= 7:  return "⭐ Forte"
    if ev_ >= 4:  return "✅ Bom"
    if ev_ >= 2:  return "➡ Marginal"
    return "❌ Sem edge"


# ─── Sharp money detection ────────────────────────────────────────────────────

def detect_sharp(
    open_line_home=None,
    current_line_home=None,
    public_pct_home=None,
    money_pct_home=None,
    steam_threshold=0.5,
):
    """
    Detecta movimentos sharp.

    Parâmetros (todos opcionais — retorna neutro se ausentes):
        open_line_home    : linha de abertura para o mandante (ex: -150)
        current_line_home : linha atual para o mandante (ex: -165)
        public_pct_home   : % de tickets do público no mandante (ex: 65)
        money_pct_home    : % do dinheiro total no mandante (ex: 40)
        steam_threshold   : queda mínima em odds para sinalizar steam

    Retorna dict com sinais detectados.
    """
    signals = []
    notes   = []

    # Steam move: linha caiu significativamente num lado
    if open_line_home is not None and current_line_home is not None:
        try:
            open_dec    = american_to_decimal(int(open_line_home))
            current_dec = american_to_decimal(int(current_line_home))
            move = open_dec - current_dec
            if abs(move) >= steam_threshold:
                fav = "mandante" if current_dec < open_dec else "visitante"
                signals.append("STEAM")
                notes.append(f"Linha moveu {abs(move):.2f} pts a favor do {fav}")
        except Exception:
            pass

    # Reverse Line Movement (RLM): público aposta num lado, linha vai pro outro
    if public_pct_home is not None and open_line_home is not None and current_line_home is not None:
        try:
            pub = to_float(public_pct_home, 50)
            open_dec    = american_to_decimal(int(open_line_home))
            current_dec = american_to_decimal(int(current_line_home))
            pub_favor_home = pub >= 55
            line_favor_home = current_dec < open_dec  # menor decimal = favorito maior
            if pub_favor_home and not line_favor_home:
                signals.append("RLM_AWAY")
                notes.append(f"RLM: {pub:.0f}% tickets no mandante mas linha moveu pro visitante")
            elif not pub_favor_home and line_favor_home:
                signals.append("RLM_HOME")
                notes.append(f"RLM: {100-pub:.0f}% tickets no visitante mas linha moveu pro mandante")
        except Exception:
            pass

    # Consenso sharp: dinheiro profissional concentrado
    if money_pct_home is not None and public_pct_home is not None:
        try:
            money = to_float(money_pct_home, 50)
            pub   = to_float(public_pct_home, 50)
            if money >= 65 and pub < 50:
                signals.append("SHARP_HOME")
                notes.append(f"Sharp: {money:.0f}% do dinheiro no mandante, só {pub:.0f}% dos tickets")
            elif (100 - money) >= 65 and pub >= 50:
                signals.append("SHARP_AWAY")
                notes.append(f"Sharp: {100-money:.0f}% do dinheiro no visitante, só {100-pub:.0f}% dos tickets")
        except Exception:
            pass

    score = len(signals)
    nivel = "FORTE" if score >= 2 else "FRACO" if score == 1 else "NEUTRO"

    return {
        "signals":       signals,
        "notes":         notes,
        "sharp_score":   score,
        "sharp_nivel":   nivel,
        "has_sharp":     score >= 1,
    }


def full_game_ev(
    prob_home_model,
    prob_away_model,
    odds_home_american=None,
    odds_away_american=None,
    ou_prob_over=None,
    ou_prob_under=None,
    ou_odds_american=-110,
    ou_line=8.5,
    open_line_home=None,
    current_line_home=None,
    public_pct_home=None,
    money_pct_home=None,
    min_ev=3.0,
):
    """
    Análise completa de EV para um jogo:
    ML home, ML away, Over, Under + sharp detection.
    """
    results = {}

    # Moneyline
    results["ml_home"] = analyze_bet(
        prob_home_model, odds_home_american, label="Moneyline Mandante", min_ev=min_ev
    )
    results["ml_away"] = analyze_bet(
        prob_away_model, odds_away_american, label="Moneyline Visitante", min_ev=min_ev
    )

    # Over/Under
    if ou_prob_over is not None:
        results["ou_over"] = analyze_bet(
            ou_prob_over / 100, ou_odds_american,
            label=f"Over {ou_line}", min_ev=min_ev
        )
    if ou_prob_under is not None:
        results["ou_under"] = analyze_bet(
            ou_prob_under / 100, ou_odds_american,
            label=f"Under {ou_line}", min_ev=min_ev
        )

    # Sharp
    results["sharp"] = detect_sharp(
        open_line_home=open_line_home,
        current_line_home=current_line_home,
        public_pct_home=public_pct_home,
        money_pct_home=money_pct_home,
    )

    # Melhor aposta com edge
    bets_with_edge = [v for k, v in results.items()
                      if isinstance(v, dict) and v.get("has_edge")]
    results["best_bet"] = max(bets_with_edge, key=lambda x: x["ev_pct"]) if bets_with_edge else None

    return results
