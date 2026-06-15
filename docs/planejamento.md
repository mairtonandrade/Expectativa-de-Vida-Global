# Planejamento do Projeto: Expectativa de Vida Global 2016–2025

Plano de execução do pipeline completo de análise e modelagem preditiva, conforme o Business Case (*Aula 18 - Atividade*). O notebook [`notebooks/projeto.ipynb`](../notebooks/projeto.ipynb) implementa cada etapa com **variáveis e colunas em português brasileiro**.

**Índice da documentação:** [README principal](../README.md) · [Documentação técnica](documentacao.md)

---

## 1. Entendimento do Desafio

| Item | Especificação |
|------|---------------|
| **Pergunta central** | Quais fatores socioeconômicos e de saúde influenciam a expectativa de vida e como prever anos futuros? |
| **Arquivo de dados** | `dados/expectativa_vida_2016_2025.csv` (~1.946 linhas, 22 colunas) |
| **Variável-alvo** | `expectativa_vida` (anos) |
| **Período** | 2016–2025 |
| **Países** | ~193 entidades únicas |

### Convenção de nomenclatura

| Fase | Nomes das colunas |
|------|-------------------|
| EDA (Etapa 1) | Originais do CSV (inglês) — apenas para inspeção |
| Etapas 2–8 | **Português brasileiro** (ver tabela abaixo) |

### Mapeamento de colunas (inglês → português)

| Original (CSV) | Nome em português |
|---|---|
| Country | `pais` |
| Year | `ano` |
| Status | `status_desenvolvimento` |
| Life expectancy | `expectativa_vida` |
| Adult Mortality | `mortalidade_adulta` |
| infant deaths | `obitos_infantis` |
| Alcohol | `consumo_alcool` |
| percentage expenditure | `gasto_saude_pct_pib` |
| Hepatitis B | `hepatite_b` |
| Measles | `sarampo` |
| BMI | `imc` |
| Total expenditure | `gasto_total_saude` |
| HIV/AIDS | `mortalidade_hiv_aids` |
| GDP | `pib` |
| Population | `populacao` |
| thinness 1-19 / 5-9 | `magreza_1_19` / `magreza_5_9` |
| Income composition | `indice_composicao_renda` |
| Schooling | `escolaridade` |

### Variáveis derivadas (engenharia)

| Variável criada | Origem | Motivação |
|---|---|---|
| `log_pib` | pib | Reduz assimetria (~26) |
| `log_populacao` | populacao | Reduz assimetria (~7) |
| `log_sarampo` | sarampo | Reduz assimetria (~9) |
| `log_gasto_saude_pct_pib` | gasto_saude_pct_pib | Reduz assimetria (~5) |
| `cobertura_vacinal_media` | hepatite_b + polio + difteria | Índice de imunização |
| `carga_doencas_infecciosas` | HIV/AIDS + sarampo | Pressão de doenças |
| `magreza_media` | magreza_1_19 + magreza_5_9 | Evita multicolinearidade |
| `razao_mortalidade_expectativa` | mortalidade_adulta / expectativa_vida | Mortalidade relativa |
| `status_codificado` | status_desenvolvimento | 1=Desenvolvido, 0=Em Desenvolvimento |
| `ano_normalizado` | ano | Tendência temporal [0, 1] |

### Variáveis preditivas finais (`colunas_preditivas`)

```
mortalidade_adulta, log_pib, escolaridade, indice_composicao_renda,
cobertura_vacinal_media, mortalidade_hiv_aids, magreza_media,
status_codificado, ano_normalizado, gasto_total_saude, imc
```

---

## 2. Etapas de Execução

### Etapa 1 — Análise Exploratória (EDA)

- [ ] Carregar `dados_brutos` com `pd.read_csv`
- [ ] Exibir dimensões, tipos, `head()`, `describe()`, `pct_ausentes`
- [ ] Histograma e boxplot da `expectativa_vida`
- [ ] Evolução anual e top 10 países
- [ ] **Q1:** distribuição (assimetria, Jarque-Bera)
- [ ] **Q2:** colunas com >10% ausentes
- [ ] **Q3:** Mann-Whitney (Em Desenvolvimento vs. Desenvolvido)
- [ ] **Q4:** assimetria de PIB, População, Sarampo

### Etapa 2 — Limpeza e Tratamento

- [ ] Normalizar colunas → traduzir para português
- [ ] Função `corrigir_numerico()` para vírgulas
- [ ] Padronizar `status_desenvolvimento` (2 categorias)
- [ ] Função `imputar_por_grupo()` (país → status → global)
- [ ] Salvar `dados/dados_limpos.csv`

### Etapa 3 — Engenharia de Variáveis

- [ ] Criar variáveis log e derivadas (tabela acima)
- [ ] Escalonar `colunas_preditivas` com `escalonador` (StandardScaler)

### Etapa 4 — Correlação e VIF

- [ ] Heatmap da `matriz_correlacao`
- [ ] Top 10 correlações com `expectativa_vida`
- [ ] `tabela_vif` — regra VIF > 10

### Etapa 5 — OLS

- [ ] `modelo_ols` com `variaveis_ols` + constante
- [ ] Benchmarks: R², R² ajustado, Durbin-Watson, Nº condição
- [ ] 4 gráficos de diagnóstico de resíduos

### Etapa 6 — Modelagem Preditiva

- [ ] Divisão: `X_treino`, `X_teste`, `y_treino`, `y_alvo_teste` (80/20)
- [ ] 6 modelos: Regressão Linear, Ridge, Lasso, Floresta Aleatória, Gradient Boosting, XGBoost
- [ ] Métricas: R² CV, R² Teste, RMSE, MAE, MAPE
- [ ] Selecionar `melhor_modelo` e exibir `importancias`

### Etapa 7 — Avaliação

- [ ] Gráfico real vs. previsto
- [ ] Erro por `status_desenvolvimento`
- [ ] Curva de aprendizado

### Etapa 8 — Previsão + Desafio Extra

- [ ] `pais_novo` (cenário base 2027)
- [ ] IC 95% via Bootstrap (500 amostras)
- [ ] `cenario_a` (+20% `gasto_total_saude`)
- [ ] `cenario_b` (`mortalidade_hiv_aids` → 0.1)
- [ ] Recomendação ao decisor público

---

## 3. Variáveis Python (referência rápida)

| Variável | Significado |
|---|---|
| `dados_brutos` | CSV original sem alterações |
| `dados` | Cópia de trabalho na EDA / limpeza |
| `dados_engenharia` | Dataset com variáveis derivadas |
| `colunas_preditivas` | Features escalonadas para ML/OLS |
| `variaveis_ols` | Mesmas colunas usadas na regressão OLS |
| `X_preditores` | Matriz de variáveis independentes |
| `y_alvo` | Vetor da variável-alvo (`expectativa_vida`) |
| `X_treino` / `X_teste` | Conjuntos de treino e teste |
| `y_treino` / `y_alvo_teste` | Alvo de treino e teste |
| `escalonador` | StandardScaler ajustado |
| `melhor_modelo` | Modelo com maior R² no teste |
| `nome_melhor_modelo` | Nome do modelo campeão |
| `pais_novo` | DataFrame do país hipotético (2027) |
| `previsao_base` | Previsão do cenário base |
| `previsao_cenario_a` / `previsao_cenario_b` | Previsões dos cenários A e B |

---

## 4. Entregáveis

| Arquivo | Conteúdo |
|---|---|
| [`notebooks/projeto.ipynb`](../notebooks/projeto.ipynb) | Pipeline completo em português |
| [`dados/dados_limpos.csv`](../dados/dados_limpos.csv) | Dataset tratado (colunas em português) |
| [`docs/planejamento.md`](planejamento.md) | Este documento |
| [`docs/documentacao.md`](documentacao.md) | Resultados e interpretações |
| [`README.md`](../README.md) | Visão geral do repositório |

---

## 5. Checklist de Conformidade com o PDF

Todos os requisitos do Business Case estão implementados. A nomenclatura em português é uma melhoria adicional para facilitar o entendimento, sem alterar a lógica do pipeline.
