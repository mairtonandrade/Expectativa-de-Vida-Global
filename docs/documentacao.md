# Documentação do Projeto: Expectativa de Vida Global 2016–2025

Documentação técnica do pipeline em [`notebooks/projeto.ipynb`](../notebooks/projeto.ipynb). Todas as variáveis e colunas utilizam **nomenclatura em português brasileiro**.

**Índice:** [README](../README.md) · [Planejamento](planejamento.md)

---

## 1. Visão Geral

**Pergunta de negócio:** Quais fatores socioeconômicos e de saúde têm maior influência sobre a expectativa de vida de um país, e como podemos usá-los para prever anos futuros com precisão adequada?

**Pipeline:**

```
dados_brutos → EDA → Limpeza → Engenharia de Variáveis → Correlação/VIF
    → OLS → ML → Avaliação → Simulação de Políticas
```

**Artefatos:**
- [`dados/dados_limpos.csv`](../dados/dados_limpos.csv) — dataset limpo, colunas em português, 0 ausências
- [`notebooks/projeto.ipynb`](../notebooks/projeto.ipynb) — 26 células, executado com sucesso

---

## 2. Dicionário de Variáveis (Português)

### Colunas base (após limpeza)

| Variável | Tipo | Domínio | Descrição |
|---|---|---|---|
| `pais` | texto | Identificação | Nome do país |
| `ano` | inteiro | Identificação | Ano de referência |
| `status_desenvolvimento` | categórica | Identificação | Em Desenvolvimento / Desenvolvido |
| `expectativa_vida` | float | **Alvo** | Expectativa de vida ao nascer (anos) |
| `mortalidade_adulta` | int | Saúde | Óbitos adultos por 1.000 hab. |
| `obitos_infantis` | int | Saúde | Óbitos infantis por 1.000 nascidos |
| `consumo_alcool` | float | Saúde | Consumo de álcool per capita (L/ano) |
| `gasto_saude_pct_pib` | float | Socioeconômico | Gasto em saúde (% do PIB per capita) |
| `hepatite_b` | float | Saúde | Cobertura vacinal Hepatite B (%) |
| `sarampo` | int | Saúde | Casos de sarampo reportados |
| `imc` | float | Saúde | Índice de Massa Corporal médio |
| `gasto_total_saude` | float | Saúde | Gasto total em saúde (%) |
| `mortalidade_hiv_aids` | float | Saúde | Óbitos HIV/AIDS por 1.000 nascidos |
| `pib` | float | Socioeconômico | PIB per capita (USD) |
| `populacao` | float | Socioeconômico | Tamanho da população |
| `magreza_1_19` / `magreza_5_9` | float | Saúde | Prevalência de magreza (%) |
| `indice_composicao_renda` | float | Socioeconômico | Índice de composição de renda (0–1) |
| `escolaridade` | float | Socioeconômico | Média de anos de escolaridade |

### Variáveis derivadas

| Variável | Fórmula |
|---|---|
| `log_pib` | log1p(pib) |
| `log_populacao` | log1p(populacao) |
| `log_sarampo` | log1p(sarampo) |
| `log_gasto_saude_pct_pib` | log1p(gasto_saude_pct_pib) |
| `cobertura_vacinal_media` | média(hepatite_b, polio, difteria) |
| `carga_doencas_infecciosas` | mortalidade_hiv_aids + sarampo |
| `magreza_media` | média(magreza_1_19, magreza_5_9) |
| `razao_mortalidade_expectativa` | mortalidade_adulta / expectativa_vida |
| `status_codificado` | 1 se Desenvolvido, 0 se Em Desenvolvimento |
| `ano_normalizado` | (ano - 2016) / 9 |

---

## 3. Análise Exploratória (EDA)

### Estrutura dos dados

| Métrica | Valor |
|---|---|
| Linhas | 1.945 |
| Colunas | 22 |
| Países únicos | 233 |

### Q1 — Distribuição da variável-alvo

| Estatística | Valor |
|---|---|
| Média | 72.53 anos |
| Mediana | 73.75 anos |
| Assimetria | -0.762 (negativa) |

**Interpretação:** Distribuição assimétrica negativa com indícios de bimodalidade (desenvolvidos vs. em desenvolvimento).

### Q3 — Mann-Whitney

Diferença **significativa** entre grupos (p ≈ 0). Países desenvolvidos vivem ~11 anos a mais.

### Q4 — Assimetria

| Variável | Assimetria | Tratamento |
|---|---|---|
| PIB | 26.40 | `log_pib` |
| População | 7.14 | `log_populacao` |
| Sarampo | 9.21 | `log_sarampo` |

---

## 4. Limpeza e Tratamento

1. Colunas traduzidas para português via `MAPEAMENTO_COLUNAS`
2. Conversão numérica com `corrigir_numerico()` (vírgulas decimais e milhares)
3. `status_desenvolvimento` padronizado: **Em Desenvolvimento** (1.669) e **Desenvolvido** (276)
4. Imputação hierárquica com `imputar_por_grupo()`: país → status → global
5. Resultado: **0 ausências** → `dados_limpos.csv`

---

## 5. Correlação e Multicolinearidade

- Maiores correlações com `expectativa_vida`: `escolaridade`, `indice_composicao_renda` (positivas); `mortalidade_adulta` (negativa)
- VIF ≤ 10 em todas as `colunas_preditivas` — multicolinearidade controlada

---

## 6. Modelagem

### OLS (`modelo_ols`)

| Indicador | Valor | Benchmark | Status |
|---|---|---|---|
| R² | 0.662 | > 0.85 | ✗ |
| R² ajustado | 0.660 | > 0.83 | ✗ |
| p-valor (F) | < 0.05 | < 0.05 | ✓ |

**Interpretação:** Modelo significativo mas com ajuste limitado — relações são não-lineares.

### Machine Learning (`melhor_modelo`)

| Modelo | R² CV | R² Teste | RMSE | MAPE |
|---|---|---|---|---|
| **Floresta Aleatória** | 0.827 | **0.882** | **2.97 anos** | **2.13%** |
| XGBoost | 0.814 | 0.810 | 3.76 anos | 2.51% |
| Regressão Linear | 0.632 | 0.731 | 4.47 anos | 4.71% |

### Importância das variáveis (Floresta Aleatória)

| Ranking | Variável | Importância |
|---|---|---|
| 1 | `mortalidade_adulta` | 0.3635 |
| 2 | `mortalidade_hiv_aids` | 0.2712 |
| 3 | `escolaridade` | 0.0690 |

---

## 7. Avaliação

- Erro menor para países **Desenvolvido** (~1.0 ano) vs. **Em Desenvolvimento** (~1.5–2.0 anos)
- Diferença treino-validação: 0.147 → possível sobreajuste, mas CV R² = 0.827 indica boa generalização

---

## 8. Previsão e Desafio Extra

### Cenário base (`pais_novo`, 2027, Em Desenvolvimento)

| Métrica | Valor |
|---|---|
| `previsao_base` | **69.05 anos** |
| IC 95% (Bootstrap) | [65.71, 70.67] anos |

### Simulação de políticas

| Cenário | Previsão | Δ vs. Base |
|---|---|---|
| **Base** | 69.05 anos | — |
| **A** (+20% `gasto_total_saude`) | 68.11 anos | -0.94 anos |
| **B** (`mortalidade_hiv_aids` → 0.1) | 69.45 anos | **+0.40 anos** |

### Recomendação

Priorizar **controle de HIV/AIDS** (Cenário B) em vez de aumento genérico de gastos com saúde.

---

## 9. Como executar

```bash
cd Expectativa-de-Vida-Global
pip install -r requirements.txt
jupyter notebook notebooks/projeto.ipynb
```

Execute todas as células (Run All) — tempo estimado: ~4 minutos.

---

## 10. Glossário de variáveis Python

| Nome no código | Significado |
|---|---|
| `dados_brutos` | CSV original |
| `dados` | Cópia para EDA/limpeza |
| `dados_engenharia` | Dataset com variáveis derivadas |
| `colunas_preditivas` | Features escalonadas para modelagem |
| `X_preditores` / `y_alvo` | Variáveis independentes e alvo |
| `X_treino` / `X_teste` | Conjuntos de treino e teste |
| `escalonador` | StandardScaler |
| `melhor_modelo` | Modelo campeão (Floresta Aleatória) |
| `pais_novo` | País hipotético para simulação |
| `previsao_base` | Previsão do cenário base |
| `cenario_a` / `cenario_b` | Cenários de política pública |
