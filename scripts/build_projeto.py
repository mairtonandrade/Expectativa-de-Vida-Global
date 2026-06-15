"""Gera o notebook do Business Case com variáveis e colunas em português brasileiro."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}

cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# Dicionário de tradução de colunas (inglês sanitizado → português)
MAPEAMENTO_PT = """
MAPEAMENTO_COLUNAS = {
    "country": "pais",
    "year": "ano",
    "status": "status_desenvolvimento",
    "life_expectancy": "expectativa_vida",
    "adult_mortality": "mortalidade_adulta",
    "infant_deaths": "obitos_infantis",
    "alcohol": "consumo_alcool",
    "percentage_expenditure": "gasto_saude_pct_pib",
    "hepatitis_b": "hepatite_b",
    "measles": "sarampo",
    "bmi": "imc",
    "underfive_deaths": "obitos_menores_5",
    "polio": "polio",
    "total_expenditure": "gasto_total_saude",
    "diphtheria": "difteria",
    "hivaids": "mortalidade_hiv_aids",
    "gdp": "pib",
    "population": "populacao",
    "thinness_119_years": "magreza_1_19",
    "thinness_59_years": "magreza_5_9",
    "income_composition_of_resources": "indice_composicao_renda",
    "schooling": "escolaridade",
}
"""

md("""# Business Case: Expectativa de Vida Global 2016–2025

**Pergunta central:** Quais fatores socioeconômicos e de saúde têm maior influência sobre a expectativa de vida de um país, e como podemos usá-los para prever anos futuros com precisão adequada?

Este notebook implementa o pipeline completo descrito no documento *Aula 18 - Atividade.pdf*.

| Etapa | Conteúdo |
|-------|----------|
| 1 | Análise Exploratória de Dados (EDA) |
| 2 | Limpeza e Tratamento de Dados |
| 3 | Engenharia de Variáveis |
| 4 | Correlação e Multicolinearidade (VIF) |
| 5 | Modelagem Estatística (OLS) |
| 6 | Modelagem Preditiva (ML) |
| 7 | Avaliação do Modelo |
| 8 | Previsão com Novos Dados + Desafio Extra |

> **Arquivo de dados:** `expectativa_vida_2016_2025.csv` (~1.946 registros, 22 colunas)  
> **Variável-alvo:** `expectativa_vida` (anos)  
> **Convenção:** Após a Etapa 2, todas as colunas e variáveis do código usam nomes em **português brasileiro**.""")

code("""# Instala dependências necessárias (corrige incompatibilidade scipy/statsmodels)
%pip install -q "statsmodels>=0.14.6" "xgboost>=2.0"

import sys
for nome_modulo in list(sys.modules):
    if nome_modulo == "statsmodels" or nome_modulo.startswith("statsmodels."):
        del sys.modules[nome_modulo]

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 11

print("Bibliotecas carregadas com sucesso.")""")

md("""---
## Etapa 1 — Análise Exploratória de Dados (EDA)

**Objetivo:** Compreender estrutura, distribuição e qualidade dos dados *antes* de qualquer transformação.

> Na EDA usamos os nomes originais do CSV (em inglês). A partir da Etapa 2, renomeamos tudo para português.""")

code("""# Carrega o dataset bruto (colunas originais em inglês)
dados_brutos = pd.read_csv("expectativa_vida_2016_2025.csv")

# Cópia para exploração inicial
dados = dados_brutos.copy()

# Nome da variável-alvo no arquivo original
coluna_alvo_original = "Life expectancy "

# Corrige vírgula como decimal em alguns registros (ex: "67,55")
dados[coluna_alvo_original] = pd.to_numeric(
    dados[coluna_alvo_original].astype(str).str.strip().str.replace(",", ".", regex=False),
    errors="coerce",
)

print("=" * 60)
print("DIMENSÕES DO DATASET")
print("=" * 60)
print(f"Linhas: {dados.shape[0]:,}  |  Colunas: {dados.shape[1]}")
print(f"Países únicos: {dados['Country'].nunique()}  |  Anos: {dados['Year'].nunique()}")

print("\\n" + "=" * 60)
print("TIPOS DE DADOS")
print("=" * 60)
display(dados.dtypes.to_frame("tipo"))

print("\\n" + "=" * 60)
print("PRIMEIRAS LINHAS")
print("=" * 60)
display(dados.head())

print("\\n" + "=" * 60)
print("ESTATÍSTICAS DESCRITIVAS")
print("=" * 60)
display(dados.describe(include="all").T)

# Percentual de valores ausentes
pct_ausentes = (dados.isnull().sum() / len(dados) * 100).round(2)
relatorio_ausentes = pct_ausentes[pct_ausentes > 0].sort_values(ascending=False)

print("\\n" + "=" * 60)
print("VALORES AUSENTES (% por coluna)")
print("=" * 60)
if len(relatorio_ausentes) > 0:
    display(relatorio_ausentes.to_frame("% ausente"))
else:
    print("Nenhum valor ausente detectado na leitura inicial.")""")

md("""### 1.2 Distribuição da variável-alvo e comparação por status de desenvolvimento""")

code("""fig, eixos = plt.subplots(1, 2, figsize=(13, 4.5))

# Histograma da expectativa de vida
eixos[0].hist(dados[coluna_alvo_original].dropna(), bins=40, color="#1A5CFF", edgecolor="white")
eixos[0].set_title("Distribuição da Expectativa de Vida")
eixos[0].set_xlabel("Anos")
eixos[0].set_ylabel("Frequência")

# Boxplot por status (categorias ainda inconsistentes nos dados brutos)
sns.boxplot(x="Status", y=coluna_alvo_original, data=dados, ax=eixos[1], palette="Set2")
eixos[1].set_title("Expectativa de Vida por Status (dados brutos)")
eixos[1].tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.show()""")

md("""### 1.3 Análise temporal e geográfica""")

code("""# Evolução média global por ano
evolucao_anual = dados.groupby("Year")[coluna_alvo_original].mean()
evolucao_anual.plot(marker="o", figsize=(10, 4), color="#1A5CFF", linewidth=2)
plt.title("Expectativa de Vida Média Global por Ano (2016–2025)")
plt.xlabel("Ano")
plt.ylabel("Anos")
plt.grid(True, alpha=0.3)
plt.show()

# Top 10 países
top10_paises = dados.groupby("Country")[coluna_alvo_original].mean().nlargest(10)
print("Top 10 países com maior expectativa de vida (média 2016–2025):")
display(top10_paises.to_frame("Expectativa (anos)"))""")

md("""### 1.4 Perguntas orientadoras (Q1–Q4)""")

code("""print("=" * 60)
print("Q1 — Qual a distribuição da variável-alvo?")
print("=" * 60)

expectativa = dados[coluna_alvo_original].dropna()
assimetria = stats.skew(expectativa)
curtose_valor = stats.kurtosis(expectativa)

print(f"  Média: {expectativa.mean():.2f} anos")
print(f"  Mediana: {expectativa.median():.2f} anos")
print(f"  Desvio padrão: {expectativa.std():.2f}")
print(f"  Assimetria: {assimetria:.3f}")
print(f"  Curtose: {curtose_valor:.3f}")

jb_estat, jb_p = stats.jarque_bera(expectativa)
print(f"  Jarque-Bera: estatística={jb_estat:.2f}, p-valor={jb_p:.4f}")

if abs(assimetria) < 0.5:
    forma = "aproximadamente simétrica (próxima da normal)"
elif assimetria > 0.5:
    forma = "assimétrica positiva (cauda longa à direita)"
else:
    forma = "assimétrica negativa (cauda longa à esquerda)"

contagens_hist, _ = np.histogram(expectativa, bins=15)
picos = sum(1 for i in range(1, len(contagens_hist)-1)
            if contagens_hist[i] > contagens_hist[i-1] and contagens_hist[i] > contagens_hist[i+1])

print(f"\\n  INTERPRETAÇÃO: A distribuição é {forma}.")
if picos >= 2:
    print("  Há indícios de bimodalidade (dois grupos: desenvolvidos vs. em desenvolvimento).")
else:
    print("  Não há evidência forte de bimodalidade.")

print("\\n" + "=" * 60)
print("Q2 — Quais colunas têm >10% de dados ausentes?")
print("=" * 60)

cols_acima_10 = pct_ausentes[pct_ausentes > 10]
if len(cols_acima_10) > 0:
    display(cols_acima_10.to_frame("% ausente"))
else:
    print("  Nenhuma coluna ultrapassa 10% na leitura inicial.")
    print("  Após conversão numérica, novos NaN podem surgir — tratados na Etapa 2.")

print("\\n" + "=" * 60)
print("Q3 — Em desenvolvimento vs. desenvolvido diferem? (Mann-Whitney)")
print("=" * 60)

status_temp = dados["Status"].str.strip().str.upper()
grupo_desenvolvimento = dados.loc[status_temp == "DEVELOPING", coluna_alvo_original].dropna()
grupo_desenvolvido = dados.loc[status_temp == "DEVELOPED", coluna_alvo_original].dropna()

u_estat, p_valor = stats.mannwhitneyu(grupo_desenvolvimento, grupo_desenvolvido, alternative="two-sided")
print(f"  Em desenvolvimento: n={len(grupo_desenvolvimento)}, média={grupo_desenvolvimento.mean():.2f} anos")
print(f"  Desenvolvido:       n={len(grupo_desenvolvido)}, média={grupo_desenvolvido.mean():.2f} anos")
print(f"  Mann-Whitney U = {u_estat:.0f}, p-valor = {p_valor:.2e}")
print(f"\\n  INTERPRETAÇÃO: Diferença {'significativa' if p_valor < 0.05 else 'não significativa'} (α=0.05).")
print(f"  Países desenvolvidos vivem em média {grupo_desenvolvido.mean() - grupo_desenvolvimento.mean():.1f} anos a mais.")

print("\\n" + "=" * 60)
print("Q4 — Variáveis com alta assimetria? (PIB, População, Sarampo)")
print("=" * 60)

print("\\n--- Problemas de qualidade identificados ---")
print(f"  Status inconsistente: {dados['Status'].unique()[:8]}...")
mort_negativa = (pd.to_numeric(dados["Adult Mortality"], errors="coerce") < 0).sum()
print(f"  Mortalidade adulta negativa: {mort_negativa} registros")
virgula_ev = dados_brutos[coluna_alvo_original].astype(str).str.contains(",", na=False).sum()
print(f"  Expectativa de vida com vírgula decimal: {virgula_ev} registros")

for nome_col in ["GDP", " Population", "Measles "]:
    nome_limpo = nome_col.strip()
    valores = pd.to_numeric(
        dados_brutos[nome_col].astype(str)
        .str.replace(r"(?<=\d),(?=\d{3})", "", regex=True)
        .str.replace(",", ".", regex=False),
        errors="coerce",
    ).dropna()
    if len(valores) > 0:
        print(f"  {nome_limpo}: assimetria = {stats.skew(valores):.2f}  →  candidata a log1p na Etapa 3")""")

md("""---
## Etapa 2 — Limpeza e Tratamento de Dados

Problemas reais do CSV: vírgulas decimais, espaços extras, valores negativos implausíveis e categorias inconsistentes.

**Entregável:** dataset sem ausências, status padronizado, colunas em português → `dados_limpos.csv`.""")

code("""# Reinicia a partir do dataset bruto
dados = dados_brutos.copy()

# --- 1. Normaliza nomes técnicos (inglês, minúsculo) ---
dados.columns = (
    dados.columns.str.strip().str.lower()
    .str.replace(" ", "_", regex=False)
    .str.replace(r"[^a-z0-9_]", "", regex=True)
    .str.replace("__", "_", regex=False)
)

# Corrige colunas de magreza após sanitização
for col in list(dados.columns):
    if "thinness" in col and "119" in col:
        dados.rename(columns={col: "thinness_119_years"}, inplace=True)
    elif "thinness" in col and "59" in col:
        dados.rename(columns={col: "thinness_59_years"}, inplace=True)

# --- 2. Traduz colunas para português brasileiro ---
""" + MAPEAMENTO_PT + """
dados.rename(columns={k: v for k, v in MAPEAMENTO_COLUNAS.items() if k in dados.columns}, inplace=True)

print("Colunas em português:")
print(dados.columns.tolist())

# --- 3. Limpa texto ---
dados["pais"] = dados["pais"].astype(str).str.strip()

def corrigir_numerico(serie):
    \"\"\"Converte strings numéricas com vírgulas (decimais e milhares) para float.\"\"\"
    return (
        serie.astype(str).str.strip()
        .str.replace(r"(?<=\d),(?=\d{3}(?:[,\s]|$))", "", regex=True)
        .str.replace(",", ".", regex=False)
        .replace({"nan": np.nan, "": np.nan, "None": np.nan})
        .pipe(pd.to_numeric, errors="coerce")
    )

# Converte colunas texto restantes (exceto pais e status)
colunas_texto = dados.select_dtypes(include=["object", "string"]).columns
for col in colunas_texto.drop(["pais", "status_desenvolvimento"], errors="ignore"):
    dados[col] = corrigir_numerico(dados[col])

dados["ano"] = pd.to_numeric(dados["ano"], errors="coerce").astype("Int64")

# --- 4. Padroniza status de desenvolvimento ---
dados["status_desenvolvimento"] = (
    dados["status_desenvolvimento"].astype(str).str.strip().str.upper()
    .map({"DEVELOPING": "Em Desenvolvimento", "DEVELOPED": "Desenvolvido"})
    .fillna("Em Desenvolvimento")
)

print(f"\\nStatus após limpeza: {dados['status_desenvolvimento'].value_counts().to_dict()}")

# --- 5. Outliers implausíveis ---
dados.loc[dados["mortalidade_adulta"] < 0, "mortalidade_adulta"] = np.nan

# --- 6. Imputação hierárquica: país → status → global ---
def imputar_por_grupo(dataframe, coluna, grupos):
    dataframe[coluna] = dataframe.groupby(grupos)[coluna].transform(
        lambda x: x.fillna(x.median()) if x.notna().any() else x
    )
    return dataframe

colunas_numericas = [c for c in dados.select_dtypes(include=[np.number]).columns if c != "ano"]

for coluna in colunas_numericas:
    dados = imputar_por_grupo(dados, coluna, ["pais"])
    dados = imputar_por_grupo(dados, coluna, ["status_desenvolvimento"])
    dados[coluna] = dados[coluna].fillna(dados[coluna].median())

dados["ano"] = dados["ano"].fillna(dados["ano"].median()).astype(int)

total_ausentes = dados.isnull().sum().sum()
print(f"\\nValores ausentes restantes: {total_ausentes}")
assert total_ausentes == 0

dados.to_csv("dados_limpos.csv", index=False)
print("Arquivo salvo: dados_limpos.csv")
display(dados.head(3))""")

md("""---
## Etapa 3 — Engenharia de Variáveis

| Variável criada | Origem | Motivação |
|---|---|---|
| `log_pib` | pib | Reduz assimetria extrema |
| `log_populacao` | populacao | Reduz assimetria |
| `log_sarampo` | sarampo | Reduz assimetria |
| `log_gasto_saude_pct_pib` | gasto_saude_pct_pib | Reduz assimetria |
| `cobertura_vacinal_media` | hepatite_b + polio + difteria | Índice de imunização |
| `carga_doencas_infecciosas` | HIV/AIDS + sarampo | Pressão de doenças |
| `magreza_media` | magreza_1_19 + magreza_5_9 | Evita multicolinearidade |
| `razao_mortalidade_expectativa` | mortalidade_adulta / expectativa_vida | Mortalidade relativa |
| `status_codificado` | status_desenvolvimento | 1=Desenvolvido, 0=Em Desenvolvimento |
| `ano_normalizado` | ano | Tendência temporal [0, 1] |""")

code("""from sklearn.preprocessing import StandardScaler

dados_engenharia = dados.copy()

# 1. Transformações logarítmicas
for coluna_origem, nome_log in [
    ("pib", "log_pib"),
    ("populacao", "log_populacao"),
    ("sarampo", "log_sarampo"),
    ("gasto_saude_pct_pib", "log_gasto_saude_pct_pib"),
]:
    dados_engenharia[nome_log] = np.log1p(dados_engenharia[coluna_origem].clip(lower=0))
    print(f"  {nome_log} criado (assimetria original: {stats.skew(dados_engenharia[coluna_origem]):.2f})")

# 2. Variáveis derivadas
dados_engenharia["cobertura_vacinal_media"] = dados_engenharia[["hepatite_b", "polio", "difteria"]].mean(axis=1)
dados_engenharia["carga_doencas_infecciosas"] = dados_engenharia["mortalidade_hiv_aids"] + dados_engenharia["sarampo"]
dados_engenharia["magreza_media"] = dados_engenharia[["magreza_1_19", "magreza_5_9"]].mean(axis=1)
dados_engenharia["razao_mortalidade_expectativa"] = (
    dados_engenharia["mortalidade_adulta"] / dados_engenharia["expectativa_vida"].clip(lower=1)
)
dados_engenharia["status_codificado"] = (dados_engenharia["status_desenvolvimento"] == "Desenvolvido").astype(int)
dados_engenharia["ano_normalizado"] = (dados_engenharia["ano"] - 2016) / 9

# Variáveis preditivas selecionadas (conforme PDF)
colunas_preditivas = [
    "mortalidade_adulta", "log_pib", "escolaridade",
    "indice_composicao_renda", "cobertura_vacinal_media",
    "mortalidade_hiv_aids", "magreza_media", "status_codificado", "ano_normalizado",
    "gasto_total_saude", "imc",
]

# 3. Escalonamento para modelos lineares
escalonador = StandardScaler()
dados_engenharia[colunas_preditivas] = escalonador.fit_transform(dados_engenharia[colunas_preditivas])

print(f"\\nVariáveis preditivas ({len(colunas_preditivas)}):")
print(colunas_preditivas)
display(dados_engenharia[colunas_preditivas + ["expectativa_vida"]].describe().T.round(3))""")

md("""---
## Etapa 4 — Correlação e Multicolinearidade

> **Regra:** VIF > 10 indica alta multicolinearidade.""")

code("""from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

colunas_correlacao = colunas_preditivas + ["expectativa_vida"]
matriz_correlacao = dados_engenharia[colunas_correlacao].corr()

mascara = np.triu(np.ones_like(matriz_correlacao, dtype=bool))
plt.figure(figsize=(11, 9))
sns.heatmap(matriz_correlacao, mask=mascara, cmap="RdBu_r", center=0,
            annot=True, fmt=".2f", linewidths=0.5, square=True)
plt.title("Matriz de Correlação — Variáveis Preditivas e Alvo")
plt.tight_layout()
plt.show()

correlacao_alvo = matriz_correlacao["expectativa_vida"].drop("expectativa_vida").abs()
print("Top 10 correlações com expectativa_vida:")
display(correlacao_alvo.sort_values(ascending=False).head(10).to_frame("|correlação|"))

variavel_top = correlacao_alvo.idxmax()
print(f"\\nINTERPRETAÇÃO: '{variavel_top}' tem a maior correlação linear com a expectativa de vida.")

# VIF
matriz_vif = add_constant(dados_engenharia[colunas_preditivas])
tabela_vif = pd.DataFrame({
    "variavel": matriz_vif.columns,
    "vif": [variance_inflation_factor(matriz_vif.values, i) for i in range(matriz_vif.shape[1])],
}).sort_values("vif", ascending=False)

print("\\nFator de Inflação de Variância (VIF):")
display(tabela_vif)

vif_alto = tabela_vif[(tabela_vif["variavel"] != "const") & (tabela_vif["vif"] > 10)]
if len(vif_alto) > 0:
    print(f"\\n  ATENÇÃO: {len(vif_alto)} variável(is) com VIF > 10.")
else:
    print("\\n  Todas as variáveis com VIF ≤ 10 — multicolinearidade controlada.")""")

md("""---
## Etapa 5 — Modelagem Estatística (OLS)

Regressão interpretável com diagnósticos de resíduo.""")

code("""import statsmodels.api as sm

variaveis_ols = colunas_preditivas  # mesmas variáveis do PDF

X_preditores = dados_engenharia[variaveis_ols]
y_alvo = dados_engenharia["expectativa_vida"]

X_com_constante = sm.add_constant(X_preditores)
modelo_ols = sm.OLS(y_alvo, X_com_constante).fit()
print(modelo_ols.summary())

print("\\n" + "=" * 60)
print("AVALIAÇÃO DOS BENCHMARKS OLS")
print("=" * 60)
print(f"  R² = {modelo_ols.rsquared:.4f}  {'✓' if modelo_ols.rsquared > 0.85 else '✗ (abaixo de 0.85)'}")
print(f"  R² ajustado = {modelo_ols.rsquared_adj:.4f}  {'✓' if modelo_ols.rsquared_adj > 0.83 else '✗ (abaixo de 0.83)'}")
print(f"  p-valor (F) = {modelo_ols.f_pvalue:.2e}  {'✓' if modelo_ols.f_pvalue < 0.05 else '✗'}")
print(f"  Durbin-Watson = {sm.stats.stattools.durbin_watson(modelo_ols.resid):.4f}")
print(f"  Nº condição = {modelo_ols.condition_number:.2f}  {'✓' if modelo_ols.condition_number < 30 else '✗ (acima de 30)'}")

fig, eixos = plt.subplots(2, 2, figsize=(12, 8))

eixos[0, 0].scatter(modelo_ols.fittedvalues, modelo_ols.resid, alpha=0.4, s=10, color="#1A5CFF")
eixos[0, 0].axhline(0, color="red", linestyle="--")
eixos[0, 0].set_title("Resíduos vs Valores Ajustados")
eixos[0, 0].set_xlabel("Valores Ajustados")
eixos[0, 0].set_ylabel("Resíduos")

sm.qqplot(modelo_ols.resid, line="s", ax=eixos[0, 1])
eixos[0, 1].set_title("Q-Q Plot dos Resíduos")

eixos[1, 0].hist(modelo_ols.resid, bins=40, color="#1A5CFF", edgecolor="white")
eixos[1, 0].set_title("Distribuição dos Resíduos")

residuos_padronizados = modelo_ols.resid / modelo_ols.resid.std()
eixos[1, 1].scatter(modelo_ols.fittedvalues, residuos_padronizados, alpha=0.4, s=10, color="#FF6B35")
eixos[1, 1].axhline(0, color="red", linestyle="--")
eixos[1, 1].set_title("Resíduos Padronizados vs Ajustados")

plt.tight_layout()
plt.show()

print("\\nINTERPRETAÇÃO: Coeficientes negativos em mortalidade e HIV indicam impacto deletério na longevidade.")""")

md("""---
## Etapa 6 — Modelagem Preditiva (Machine Learning)

Comparamos 6 algoritmos com validação cruzada (5-fold).""")

code("""from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    import xgboost as xgb
    tem_xgboost = True
except ImportError:
    tem_xgboost = False
    print("XGBoost não instalado — modelo omitido da comparação.")

def erro_percentual_absoluto_medio(y_real, y_previsto):
    \"\"\"MAPE — Erro Percentual Absoluto Médio.\"\"\"
    mascara = y_real != 0
    return np.mean(np.abs((y_real[mascara] - y_previsto[mascara]) / y_real[mascara])) * 100

# Divisão treino (80%) / teste (20%)
X_treino, X_teste, y_treino, y_alvo_teste = train_test_split(
    X_preditores, y_alvo, test_size=0.2, random_state=42
)
print(f"Amostras treino: {X_treino.shape[0]} | teste: {X_teste.shape[0]}")

modelos = {
    "Regressão Linear": LinearRegression(),
    "Ridge (alpha=1)": Ridge(alpha=1.0),
    "Lasso (alpha=0.1)": Lasso(alpha=0.1, max_iter=10000),
    "Floresta Aleatória": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
}
if tem_xgboost:
    modelos["XGBoost"] = xgb.XGBRegressor(n_estimators=200, random_state=42, verbosity=0)

validacao_cruzada = KFold(n_splits=5, shuffle=True, random_state=42)
resultados = []
melhor_modelo, nome_melhor_modelo, melhor_r2 = None, "", -np.inf

for nome, modelo in modelos.items():
    r2_cv = cross_val_score(modelo, X_treino, y_treino, cv=validacao_cruzada, scoring="r2").mean()
    modelo.fit(X_treino, y_treino)
    previsoes_teste = modelo.predict(X_teste)

    resultados.append({
        "Modelo": nome,
        "R² CV": round(r2_cv, 4),
        "R² Teste": round(r2_score(y_alvo_teste, previsoes_teste), 4),
        "RMSE (anos)": round(np.sqrt(mean_squared_error(y_alvo_teste, previsoes_teste)), 3),
        "MAE (anos)": round(mean_absolute_error(y_alvo_teste, previsoes_teste), 3),
        "MAPE (%)": round(erro_percentual_absoluto_medio(y_alvo_teste.values, previsoes_teste), 2),
    })

    r2_teste = r2_score(y_alvo_teste, previsoes_teste)
    if r2_teste > melhor_r2:
        melhor_r2 = r2_teste
        melhor_modelo = modelo
        nome_melhor_modelo = nome

tabela_resultados = pd.DataFrame(resultados).sort_values("R² Teste", ascending=False)
print("\\nComparativo de Modelos:")
display(tabela_resultados)

print(f"\\nMelhor modelo: {nome_melhor_modelo} (R² Teste = {melhor_r2:.4f})")
print("INTERPRETAÇÃO: Modelos não-lineares capturam interações que a regressão linear não modela.")""")

code("""# Importância das variáveis preditivas
if hasattr(melhor_modelo, "feature_importances_"):
    importancias = pd.Series(
        melhor_modelo.feature_importances_, index=variaveis_ols
    ).sort_values(ascending=True)

    importancias.plot(kind="barh", figsize=(10, 6), color="#1A5CFF")
    plt.title(f"Importância das Variáveis — {nome_melhor_modelo}")
    plt.xlabel("Importância")
    plt.tight_layout()
    plt.show()

    print("INTERPRETAÇÃO — Top 3 fatores mais importantes:")
    for variavel, valor in importancias.tail(3).items():
        print(f"  • {variavel}: {valor:.4f}")
else:
    coeficientes = pd.Series(np.abs(melhor_modelo.coef_), index=variaveis_ols).sort_values(ascending=True)
    coeficientes.plot(kind="barh", figsize=(10, 6), color="#1A5CFF")
    plt.title(f"Magnitude dos Coeficientes — {nome_melhor_modelo}")
    plt.tight_layout()
    plt.show()""")

md("""---
## Etapa 7 — Avaliação do Modelo""")

code("""from sklearn.model_selection import learning_curve

previsoes_melhor = melhor_modelo.predict(X_teste)

fig, eixo = plt.subplots(figsize=(8, 6))
eixo.scatter(y_alvo_teste, previsoes_melhor, alpha=0.5, s=20, color="#1A5CFF", edgecolors="white", linewidth=0.3)
limites = [min(y_alvo_teste.min(), previsoes_melhor.min()) - 1,
           max(y_alvo_teste.max(), previsoes_melhor.max()) + 1]
eixo.plot(limites, limites, "r--", lw=2, label="Predição perfeita")
eixo.set_xlabel("Expectativa de Vida Real (anos)")
eixo.set_ylabel("Expectativa de Vida Prevista (anos)")
eixo.set_title(f"Real vs. Previsto — {nome_melhor_modelo}")
eixo.legend()
plt.tight_layout()
plt.show()

# Erro por status de desenvolvimento
dados_teste = pd.DataFrame({
    "valor_real": y_alvo_teste.values,
    "valor_previsto": previsoes_melhor,
    "status_desenvolvimento": dados_engenharia.loc[y_alvo_teste.index, "status_desenvolvimento"].values,
})
dados_teste["erro_absoluto"] = (dados_teste["valor_previsto"] - dados_teste["valor_real"]).abs()

print("Erro absoluto por status de desenvolvimento (anos):")
display(dados_teste.groupby("status_desenvolvimento")["erro_absoluto"].describe().round(3))

print("\\nINTERPRETAÇÃO:")
for status in dados_teste["status_desenvolvimento"].unique():
    media_erro = dados_teste.loc[dados_teste["status_desenvolvimento"] == status, "erro_absoluto"].mean()
    print(f"  • {status}: erro médio de {media_erro:.2f} anos")

# Curva de aprendizado
tamanhos_treino, scores_treino, scores_validacao = learning_curve(
    melhor_modelo, X_treino, y_treino, cv=5, scoring="r2",
    train_sizes=np.linspace(0.1, 1.0, 10), random_state=42,
)

plt.figure(figsize=(9, 5))
plt.plot(tamanhos_treino, scores_treino.mean(axis=1), "o-", label="Treino", color="#1A5CFF")
plt.plot(tamanhos_treino, scores_validacao.mean(axis=1), "o-", label="Validação", color="#FF6B35")
plt.fill_between(tamanhos_treino,
                 scores_validacao.mean(axis=1) - scores_validacao.std(axis=1),
                 scores_validacao.mean(axis=1) + scores_validacao.std(axis=1), alpha=0.15)
plt.xlabel("Tamanho do conjunto de treino")
plt.ylabel("R²")
plt.title("Curva de Aprendizado")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

diferenca_treino_validacao = scores_treino.mean(axis=1)[-1] - scores_validacao.mean(axis=1)[-1]
print(f"\\nDiferença Treino-Validação (100% dados): {diferenca_treino_validacao:.4f}")
if diferenca_treino_validacao > 0.1:
    print("  INTERPRETAÇÃO: Diferença elevada → possível sobreajuste (overfitting).")
else:
    print("  INTERPRETAÇÃO: Diferença moderada → boa generalização.")""")

md("""---
## Etapa 8 — Previsão com Novos Dados + Desafio Extra

Simulamos um país hipotético **em desenvolvimento** (ano 2027):

- **Cenário A:** +20% em `gasto_total_saude`
- **Cenário B:** `mortalidade_hiv_aids` reduzida para 0.1

IC 95% via **Bootstrap** (500 amostras).""")

code("""from sklearn.utils import resample

# País hipotético — valores das variáveis preditivas (antes do escalonamento)
pais_novo = pd.DataFrame([{
    "mortalidade_adulta": 145,
    "log_pib": np.log1p(4200),
    "escolaridade": 11.5,
    "indice_composicao_renda": 0.62,
    "cobertura_vacinal_media": 82.0,
    "mortalidade_hiv_aids": 0.4,
    "magreza_media": 6.5,
    "status_codificado": 0,              # Em Desenvolvimento
    "ano_normalizado": (2027 - 2016) / 9,
    "gasto_total_saude": 6.1,
    "imc": 24.5,
}])

pais_novo_escalonado = escalonador.transform(pais_novo[variaveis_ols])
previsao_base = melhor_modelo.predict(pais_novo_escalonado)[0]

print("=" * 60)
print("PREVISÃO — CENÁRIO BASE (país em desenvolvimento, 2027)")
print("=" * 60)
print(f"  Expectativa de vida prevista: {previsao_base:.2f} anos")

# Bootstrap — 500 amostras
previsoes_bootstrap = []
for i in range(500):
    X_amostra, y_amostra = resample(X_treino, y_treino, random_state=i)
    modelo_boot = RandomForestRegressor(n_estimators=50, random_state=42)
    modelo_boot.fit(X_amostra, y_amostra)
    previsoes_bootstrap.append(modelo_boot.predict(pais_novo_escalonado)[0])

ic_inferior = np.percentile(previsoes_bootstrap, 2.5)
ic_superior = np.percentile(previsoes_bootstrap, 97.5)
print(f"  IC 95% (Bootstrap): [{ic_inferior:.2f}, {ic_superior:.2f}] anos")

print("\\n" + "=" * 60)
print("DESAFIO EXTRA — SIMULAÇÃO DE POLÍTICAS PÚBLICAS")
print("=" * 60)

# Cenário A: +20% gastos com saúde
cenario_a = pais_novo.copy()
cenario_a["gasto_total_saude"] *= 1.20
previsao_cenario_a = melhor_modelo.predict(escalonador.transform(cenario_a[variaveis_ols]))[0]

# Cenário B: HIV/AIDS reduzido
cenario_b = pais_novo.copy()
cenario_b["mortalidade_hiv_aids"] = 0.1
previsao_cenario_b = melhor_modelo.predict(escalonador.transform(cenario_b[variaveis_ols]))[0]

print(f"  Base:                    {previsao_base:.2f} anos")
print(f"  A (+20% gastos saúde):   {previsao_cenario_a:.2f} anos  (Δ = {previsao_cenario_a - previsao_base:+.2f})")
print(f"  B (HIV/AIDS → 0.1):      {previsao_cenario_b:.2f} anos  (Δ = {previsao_cenario_b - previsao_base:+.2f})")

nomes_cenarios = ["Base", "A (+20% Saúde)", "B (HIV→0.1)"]
valores_previsao = [previsao_base, previsao_cenario_a, previsao_cenario_b]
cores = ["#1A5CFF", "#FFB347", "#77DD77"]

plt.figure(figsize=(8, 5))
barras = plt.bar(nomes_cenarios, valores_previsao, color=cores, edgecolor="white", linewidth=1.5)
plt.axhline(ic_inferior, color="gray", linestyle=":", alpha=0.7, label=f"IC 95% inferior ({ic_inferior:.1f})")
plt.axhline(ic_superior, color="gray", linestyle=":", alpha=0.7, label=f"IC 95% superior ({ic_superior:.1f})")
plt.ylabel("Expectativa de Vida Prevista (anos)")
plt.title("Comparativo de Cenários Políticos")
for barra, valor in zip(barras, valores_previsao):
    plt.text(barra.get_x() + barra.get_width()/2, barra.get_height() + 0.3,
             f"{valor:.2f}", ha="center", fontweight="bold")
plt.legend()
plt.tight_layout()
plt.show()

print("\\n" + "=" * 60)
print("RECOMENDAÇÃO AO DECISOR PÚBLICO")
print("=" * 60)
delta_a = previsao_cenario_a - previsao_base
delta_b = previsao_cenario_b - previsao_base

if delta_b > delta_a:
    print(f"  Redução focalizada de HIV/AIDS (Cenário B) gera ganho de {delta_b:.2f} anos,")
    print(f"  superando o aumento de 20% nos gastos com saúde (Δ = {delta_a:.2f} anos).")
    print("  → Priorizar programas de controle de epidemias e HIV/AIDS.")
else:
    print(f"  Aumento de 20% nos gastos com saúde (Cenário A) gera ganho de {delta_a:.2f} anos,")
    print(f"  superando a redução de HIV/AIDS (Δ = {delta_b:.2f} anos).")
    print("  → Ampliar investimentos em infraestrutura de saúde.")""")

md("""---
## Conclusão

Pipeline completo executado. Entregáveis:

1. `dados_limpos.csv` — dataset tratado, colunas em português, zero ausências
2. EDA com respostas às perguntas Q1–Q4
3. Modelo OLS interpretável + modelos preditivos comparados
4. Avaliação com curva de aprendizado
5. Simulação de políticas públicas com recomendação baseada em dados""")

nb["cells"] = cells

with open("../notebooks/projeto.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook gerado: projeto.ipynb ({len(cells)} células)")
