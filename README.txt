MLB Fusion v3 — Sharp + EV + Kelly + Monte Carlo + ML
======================================================

Fusão dos Projetos A (MLB Sharp Auto Pro) e B (MLB EV System).
Combina o melhor dos dois em um único sistema modular.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ESTRUTURA
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

mlb_fusion/
├── mlb_treinar_modelos.py     Treinador ML v3
├── app_dashboard.py           Dashboard Streamlit completo
├── requirements.txt           Dependências
└── modules/
    ├── utils.py               Helpers, park factors, constantes
    ├── statcast.py            Statcast pitch a pitch + matchup
    ├── monte_carlo.py         Poisson Dixon-Coles + Pythagorean
    ├── ou_ks.py               Over/Under (xFIP) + modelo de K's
    ├── ev_kelly.py            EV, Kelly, Sharp money, RLM
    ├── parlays.py             Bilhetes Diamante/Ouro/Prata
    └── relatorios.py          TXT, CSV, XLSX

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PASSO 1 — INSTALAR
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

pip install -r requirements.txt

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PASSO 2 — TREINAR
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

python mlb_treinar_modelos.py treinar --inicio 2023-03-30 --fim 2026-05-01

Saídas:
  dados/historico_jogos.csv
  dados/dataset_ml_mlb.csv
  dados/estado_times_mlb.csv
  modelos/modelo_vencedor.joblib
  modelos/modelo_corridas_home.joblib
  modelos/modelo_corridas_away.joblib

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PASSO 3 — ABRIR DASHBOARD
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

streamlit run app_dashboard.py

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ABAS DO DASHBOARD
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Analisar hoje
   - Busca schedule via MLB API
   - Baixa Statcast (janela configurável)
   - Gera bullpen automático (inning 6+)
   - Busca clima via Open-Meteo (sem chave)
   - Analisa todos os jogos em paralelo (ThreadPoolExecutor)
   - Cards de métricas + gráfico de confiança
   - Tabela completa com todas as colunas
   - Download CSV e Excel

2. Palpites
   - Tabela resumida ordenada por confiança
   - Download TXT e CSV

3. Corridas esperadas
   - Total esperado por jogo
   - Linha sugerida + lado (OVER/UNDER)
   - Download TXT e CSV

4. EV & Sharp
   - Expected Value por aposta
   - Kelly Criterion fracionado
   - Detecção de Sharp money:
     * Steam move (linha caiu >= 0.5 pts)
     * Reverse Line Movement (RLM)
     * Consenso sharp (dinheiro vs tickets)

5. Parlays
   - Bilhetes Diamante / Ouro / Prata
   - EV combinado + probabilidade conjunta
   - Stake sugerido via Kelly fracionado

6. Matchups
   - Lineup mandante atacando vs pitcher visitante
   - Lineup visitante atacando vs pitcher mandante
   - Stats por rebatedor (wOBA, xwOBA, ISO, K%, whiff)

7. Features ML
   - Vetor de features enviado ao modelo para cada jogo

8. Como treinar
   - Documentação inline

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ATIVANDO EV E SHARP MONEY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Na aba "Analisar hoje", preencha:

  Linha O/U            : 8.5 (padrão)
  Odds mandante        : formato americano, ex: -150
  Odds visitante       : formato americano, ex: +130
  Linha de abertura    : para detectar steam move, ex: -140
  % tickets mandante   : ex: 65 (65% do público apostou no mandante)
  % dinheiro mandante  : ex: 40 (40% do dinheiro foi no mandante)

O sistema detecta automaticamente:
  STEAM      — linha caiu >= 0.5 pts após abertura
  RLM_HOME   — público aposta no visitante mas linha vai pro mandante
  RLM_AWAY   — público aposta no mandante mas linha vai pro visitante
  SHARP_HOME — >= 65% do dinheiro no mandante com < 50% dos tickets
  SHARP_AWAY — >= 65% do dinheiro no visitante com < 50% dos tickets

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MODELO ML v3
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Algoritmo  : GradientBoostingClassifier + CalibratedClassifierCV (isotonic)
Split      : Temporal (treino até set/2025, teste out/2025-mai/2026)
CV         : TimeSeriesSplit 5 folds
Features   : 29 (forma recente + momentum + Pythagorean)
Regressores: RandomForestRegressor para corridas mandante e visitante

Compatibilidade: aceita modelos v1 (34 features), v2 (25 features)
e v3 (29 features) sem erro — colunas ausentes preenchidas com
valores neutros automaticamente.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ORIGEM DO CÓDIGO
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Do Projeto A (MLB Sharp Auto Pro):
  + Coleta Statcast pitch a pitch (xwOBA, SwStr, arsenal)
  + Lineup oficial via feed MLB + fallback roster
  + Clima automático via Open-Meteo sem chave de API
  + Park factors automático via Statcast recente
  + Split temporal no treinamento
  + Calibração isotônica (CalibratedClassifierCV)
  + TimeSeriesSplit cross-validation
  + Paralelização (ThreadPoolExecutor)
  + Scorecard de qualidade FORTE/MÉDIA/FRACA/INSUFICIENTE
  + Relatórios TXT, CSV e XLSX

Do Projeto B (MLB EV System):
  + Expected Value por aposta (ML, OU)
  + Kelly Criterion fracionado
  + Sharp money detection (Steam, RLM, Consenso)
  + Modelo de Strikeouts por pitcher (K/9 + adversário)
  + Over/Under com xFIP e OPS blend
  + Gerador de parlays tiered (Diamante/Ouro/Prata)
  + Lambda Dixon-Coles com ERA/FIP/xFIP ponderados
  + Park factors com fuzzy match por nome de estádio

Novidades v3:
  + Momentum como feature ML (win_rate_10 - win_rate_20)
  + Pythagorean diff como feature ML
  + Compatibilidade automática com modelos v1, v2 e v3
  + Módulos independentes e testáveis
