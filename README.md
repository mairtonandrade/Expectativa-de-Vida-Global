# Expectativa de Vida Global 2016–2025

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Licença](https://img.shields.io/badge/Licença-Acadêmico-green.svg)]()

Projeto de **Ciência de Dados** desenvolvido para o módulo Python Avançado (Digital College). Constrói um pipeline completo de análise exploratória, limpeza de dados, engenharia de variáveis e modelagem preditiva para estimar a **expectativa de vida** de países a partir de indicadores socioeconômicos e de saúde (dados inspirados na OMS).

**Repositório:** [github.com/mairtonandrade/Expectativa-de-Vida-Global](https://github.com/mairtonandrade/Expectativa-de-Vida-Global)

---

## Pergunta central

> Quais fatores socioeconômicos e de saúde têm maior influência sobre a expectativa de vida de um país, e como podemos usá-los para prever anos futuros com precisão adequada?

---

## Estrutura do projeto

```
Expectativa-de-Vida-Global/
├── README.md                 # Este arquivo — visão geral e como executar
├── requirements.txt          # Dependências Python
├── dados/
│   ├── expectativa_vida_2016_2025.csv   # Dataset bruto (~1.945 registros)
│   └── dados_limpos.csv                 # Dataset tratado (gerado na Etapa 2)
├── docs/
│   ├── planejamento.md       # Plano de execução etapa a etapa
│   └── documentacao.md       # Resultados, interpretações e glossário
├── notebooks/
│   └── projeto.ipynb         # Pipeline completo (8 etapas)
└── scripts/
    └── build_projeto.py      # Gerador do notebook (desenvolvimento)
```

---

## Principais resultados

| Etapa | Destaque |
|-------|----------|
| **EDA** | Diferença significativa entre países em desenvolvimento e desenvolvidos (Mann-Whitney, p ≈ 0) |
| **Limpeza** | 0 valores ausentes após imputação hierárquica; colunas em português |
| **OLS** | Modelo significativo (R² ≈ 0,66) — baseline interpretável |
| **ML** | **Floresta Aleatória** campeã: R² teste **0,88**, RMSE **2,97 anos**, MAPE **2,13%** |
| **Fatores-chave** | `mortalidade_adulta`, `mortalidade_hiv_aids`, `escolaridade` |
| **Simulação** | Controle de HIV/AIDS (+0,40 anos) supera aumento genérico de gastos em saúde |

Detalhes completos em [`docs/documentacao.md`](docs/documentacao.md).

---

## Como executar

### 1. Clonar o repositório

```bash
git clone https://github.com/mairtonandrade/Expectativa-de-Vida-Global.git
cd Expectativa-de-Vida-Global
```

### 2. Criar ambiente virtual (recomendado)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
```

### 3. Instalar dependências

```bash
pip install -r requirements.txt
```

### 4. Abrir o notebook

```bash
jupyter notebook notebooks/projeto.ipynb
```

Execute **Run All** (tempo estimado: ~4–6 minutos; o Bootstrap com 500 amostras é a etapa mais demorada).

> O notebook detecta automaticamente a pasta `dados/` na raiz do projeto.

---

## Pipeline (8 etapas)

| # | Etapa | Entregável |
|---|--------|------------|
| 1 | Análise Exploratória (EDA) | Q1–Q4 respondidas, gráficos de distribuição e tendência |
| 2 | Limpeza e Tratamento | `dados/dados_limpos.csv` |
| 3 | Engenharia de Variáveis | Logs, índices compostos, escalonamento |
| 4 | Correlação e VIF | Heatmap, multicolinearidade |
| 5 | Regressão OLS | Coeficientes interpretáveis + diagnóstico de resíduos |
| 6 | Modelagem Preditiva | Comparação de 6 algoritmos (Linear, Ridge, Lasso, RF, GB, XGBoost) |
| 7 | Avaliação | Real vs. previsto, erro por status, curva de aprendizado |
| 8 | Previsão + Desafio Extra | Cenários A/B de política pública com IC 95% (Bootstrap) |

Planejamento detalhado: [`docs/planejamento.md`](docs/planejamento.md).

---

## Dataset

| Item | Descrição |
|------|-----------|
| **Arquivo** | `dados/expectativa_vida_2016_2025.csv` |
| **Registros** | ~1.945 linhas × 22 colunas |
| **Variável-alvo** | `expectativa_vida` (anos) |
| **Período** | 2016–2025 |
| **Desafios reais** | Vírgulas decimais, status inconsistente, outliers implausíveis |

Após a Etapa 2, todas as colunas são renomeadas para **português brasileiro** (`pais`, `mortalidade_adulta`, `escolaridade`, etc.).

---

## Tecnologias

- **Python 3.10+**
- pandas, NumPy, Matplotlib, Seaborn
- SciPy (testes estatísticos)
- statsmodels (OLS, VIF)
- scikit-learn (ML, validação cruzada)
- XGBoost (gradient boosting)

---

## Autor

**Mairton Andrade** — Digital College · Módulo 03 Python Avançado

---

## Licença

Projeto acadêmico. Uso livre para fins educacionais, com atribuição.
