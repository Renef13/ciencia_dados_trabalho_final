import json
from pathlib import Path

def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source}

def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    }

metadata = {
    "kernelspec": {"display_name": "Python 3.12 (ciencia-dados)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

cells = []
cells.append(markdown("# Regressão Linear Aplicada ao California Housing\n\nAnálise reproduzível de uma única regressão linear múltipla por MQO."))
cells.append(markdown("## 1. Setup"))
cells.append(code(r'''import os
import subprocess
import sys

# No Colab, baixa o repositório para ter os dados e os módulos do projeto.
if "google.colab" in sys.modules and not os.path.exists("modelo_mqo.py"):
    subprocess.run(["git", "clone", "-q", "https://github.com/Renef13/ciencia_dados_trabalho_final.git"], check=True)
    os.chdir("ciencia_dados_trabalho_final")
    sys.path.insert(0, os.getcwd())

import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from statsmodels.stats.diagnostic import het_breuschpagan, het_white, linear_reset
from statsmodels.stats.stattools import jarque_bera
from modelo_mqo import SPECS
from mqo_espacial import make_designs
from vizinhanca_mqo import fit_log_ols

warnings.filterwarnings("ignore", category=FutureWarning)
RANDOM_STATE = 42
ROOT = Path.cwd()
DATA_PATH = ROOT / "data" / "california_housing.csv"
FIGURES = ROOT / "figuras"
RESULTS = ROOT / "resultados"
FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.float_format", lambda value: f"{value:,.4f}")
print(f"Base: {DATA_PATH}")
print(f"Figuras: {FIGURES}")
print(f"Resultados: {RESULTS}")'''))

cells.append(markdown("## 2. Cenário e dados\n\nA resposta é `MedHouseVal`, em unidades de US$ 100 mil, em cada grupo de blocos censitários da Califórnia.\n\nOs oito preditores são `MedInc` (renda mediana), `HouseAge` (idade mediana dos imóveis), `AveRooms` e `AveBedrms` (cômodos e dormitórios médios), `Population` (população), `AveOccup` (ocupação média), `Latitude` e `Longitude` (localização)."))
cells.append(code(r'''df = pd.read_csv(DATA_PATH)
TARGET = "MedHouseVal"
FEATURES = [column for column in df.columns if column != TARGET]
X = df[FEATURES].copy()
y = df[TARGET].copy()

assert len(df) == 20_640, "A base California Housing deveria ter 20.640 linhas."
assert df.isna().sum().sum() == 0, "A base contém valores ausentes."
print(f"n = {len(df):,}; preditores = {len(FEATURES)}")
display(df.describe().T)

ceiling = y.max()
ceiling_pct = y.eq(ceiling).mean() * 100
fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(y, bins=40, ax=ax, color="#2563eb")
ax.axvline(ceiling, color="#dc2626", linestyle="--", label=f"teto {ceiling:g} ({ceiling_pct:.2f}%)")
ax.set(title="Distribuição de MedHouseVal", xlabel="MedHouseVal", ylabel="Frequência")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "01_distribuicao_alvo.png", dpi=180)
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
panels = [
    ("MedInc", "Renda mediana (US$ mil)", 10, "linear"),
    ("HouseAge", "Idade mediana das moradias (anos)", 1, "linear"),
    ("AveRooms", "Cômodos por domicílio (escala log)", 1, "log"),
    ("AveOccup", "Moradores por domicílio (escala log)", 1, "log"),
]
for ax, (feature, label, multiplier, scale) in zip(axes.flat, panels):
    dots = ax.hexbin(
        df[feature] * multiplier, y * 100, xscale=scale, gridsize=32, mincnt=1,
        cmap="Blues", norm="log", vmin=1, vmax=1000,
    )
    ax.set(xlabel=label, ylabel="Valor mediano (US$ mil)")
fig.suptitle("Características das regiões e valor mediano dos imóveis")
fig.colorbar(dots, ax=axes, label="Número de regiões", ticks=[1, 10, 100, 1000])
fig.savefig(FIGURES / "02_preditores_vs_valor.png", dpi=180)
plt.show()

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(df.corr(numeric_only=True), cmap="vlag", center=0, annot=True, fmt=".2f", ax=ax)
ax.set_title("Correlação entre variáveis")
fig.tight_layout()
fig.savefig(FIGURES / "03_correlacao.png", dpi=180)
plt.show()'''))

cells.append(markdown("## 3. Separação estratificada entre treino e teste\n\nA parte reservada fica intocada até a validação final."))
cells.append(code(r'''y_bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
X_dev, X_res, y_dev, y_res = train_test_split(
    X, y, test_size=0.20, stratify=y_bins, random_state=RANDOM_STATE
)
assert len(y_dev) == 16_512 and len(y_res) == 4_128

fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(y_dev, bins=40, stat="density", color="#2563eb", alpha=.45, label="desenvolvimento", ax=ax)
sns.histplot(y_res, bins=40, stat="density", color="#f97316", alpha=.45, label="reservada", ax=ax)
ax.set(title="Distribuição do alvo após a separação", xlabel="MedHouseVal")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "04_separacao_estratificada.png", dpi=180)
plt.show()
display(pd.DataFrame({"desenvolvimento": y_dev.describe(), "reservada": y_res.describe()}))'''))

cells.append(markdown("## 4. MQO com inferência estatística\n\nA tabela de ablação usa os mesmos 10 folds estratificados e três repetições, apenas no treino. Ao calcular a média do log dos preços dos vizinhos, a linha de treino é excluída da própria vizinhança. Para prever uma região de validação ou teste, consultamos somente preços conhecidos do treino. A variável espacial pressupõe que preços de outras regiões estejam disponíveis no uso real. WLS participa da ablação, e o ajuste final é MQO."))
cells.append(code(r'''selection = json.loads((RESULTS / "18_especificacao_mqo_refinada.json").read_text(encoding="utf-8"))
spec = SPECS[selection["base"]]
display(pd.read_csv(RESULTS / "13_ablacao_mqo_resumo.csv"))
display(pd.read_csv(RESULTS / "17_refinamento_mqo_resumo.csv"))
incremental = pd.read_csv(RESULTS / "16_refinamento_mqo_folds.csv")
incremental = incremental.loc[incremental["etapa"] != "isolado"]
if not incremental.empty:
    display(incremental.groupby(["etapa", "variante"])[
        ["acerto_10_pct", "mae_usd", "margem_90_pct"]
    ].mean())
print(f"Especificação escolhida: {selection['variante']}")
print(f"Refinamentos: {selection['blocos']}; corte de Cook: {selection['cook']}")
X_dev_sm, X_res_sm = make_designs(X_dev, y_dev, X_res, spec, selection)
response = np.log(y_dev) if selection["log_alvo"] else y_dev
response_scale = "log do valor mediano" if selection["log_alvo"] else "valor mediano original"
if selection["cook"]:
    _, keep = fit_log_ols(X_dev_sm.to_numpy(), response.to_numpy(), trim_cook=True)
    X_dev_sm, response = X_dev_sm.iloc[keep], response.iloc[keep]
ols_model = sm.OLS(response, X_dev_sm).fit()
ols_hc3 = ols_model.get_robustcov_results(cov_type="HC3")

ci = ols_model.conf_int()
inference = pd.DataFrame({
    "coeficiente": ols_model.params,
    "erro_padrao": ols_model.bse,
    "t": ols_model.tvalues,
    "p_valor": ols_model.pvalues,
    "ic95_inf": ci.iloc[:, 0],
    "ic95_sup": ci.iloc[:, 1],
    "p_valor_hc3": ols_hc3.pvalues,
})
inference.to_csv(RESULTS / "03_inferencia_mqo.csv")
summary_mqo = pd.DataFrame([{
    "escala": response_scale,
    "r2": ols_model.rsquared,
    "r2_ajustado": ols_model.rsquared_adj,
    "sqr": ols_model.ssr,
    "f": ols_model.fvalue,
    "p_valor_f": ols_model.f_pvalue,
}])
summary_mqo.to_csv(RESULTS / "04_resumo_mqo.csv", index=False)
display(inference)
display(summary_mqo)
equation = f"{ols_model.params['const']:.5g}" + "".join(
    f" {coef:+.5g} × {name}" for name, coef in ols_model.params.drop("const").items()
)
print(f"Equação estimada na escala de {response_scale}:", equation)'''))

cells.append(markdown("## 5. Diagnóstico e validação dos pressupostos\n\nRESET de Ramsey avalia a forma funcional. Breusch–Pagan e White avaliam a variância dos erros. Para White, a regressão auxiliar usa quadrados e interações dos oito preditores de origem. Jarque–Bera avalia normalidade e o VIF mede a dependência linear entre os termos. Quando o modelo inclui preços de vizinhos, os testes t e F e os erros-padrão HC3 devem ser lidos com cautela, pois o preditor usa outros alvos do treino e a dependência espacial pode persistir."))
cells.append(code(r'''fitted = ols_model.fittedvalues
residuals = ols_model.resid
bp_lm, bp_pvalue, _, _ = het_breuschpagan(residuals, X_dev_sm)
white_inputs = X_dev.loc[X_dev_sm.index]
white_design = sm.add_constant((white_inputs - white_inputs.mean()) / white_inputs.std(), has_constant="add")
white_lm, white_pvalue, _, _ = het_white(residuals, white_design)
reset_result = linear_reset(ols_model, power=2, use_f=True, cov_type="HC3")
jb_stat, jb_pvalue, skew, kurtosis = jarque_bera(residuals)
predictor_correlation = X_dev_sm.drop(columns="const").corr()
vif = pd.Series(
    np.diag(np.linalg.inv(predictor_correlation.to_numpy())),
    index=predictor_correlation.columns,
    name="vif",
).rename_axis("termo").reset_index()
diagnostics = pd.DataFrame([
    {"teste": "Ramsey RESET (HC3)", "h0": "forma funcional adequada", "estatistica": float(reset_result.fvalue), "p_valor": float(reset_result.pvalue)},
    {"teste": "Breusch-Pagan", "h0": "homocedasticidade", "estatistica": bp_lm, "p_valor": bp_pvalue},
    {"teste": "White (preditores de origem)", "h0": "homocedasticidade", "estatistica": white_lm, "p_valor": white_pvalue},
    {"teste": "Jarque-Bera", "h0": "resíduos normais", "estatistica": jb_stat, "p_valor": jb_pvalue},
])
diagnostics["decisao_5pct"] = np.where(diagnostics["p_valor"] < .05, "rejeitar H0", "não rejeitar H0")
diagnostics.to_csv(RESULTS / "06_diagnosticos_mqo.csv", index=False)
vif.to_csv(RESULTS / "07_vif.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
sns.scatterplot(x=fitted, y=residuals, s=10, alpha=.35, ax=axes[0, 0])
axes[0, 0].axhline(0, color="black", linewidth=1)
axes[0, 0].set(title="Resíduos × ajustados", xlabel="Ajustados", ylabel="Resíduos")
sm.qqplot(residuals, line="s", ax=axes[0, 1])
axes[0, 1].set_title("QQ-plot dos resíduos")
sns.histplot(residuals, bins=40, ax=axes[1, 0], color="#2563eb")
axes[1, 0].set_title("Histograma dos resíduos")
sns.scatterplot(x=fitted, y=np.sqrt(np.abs(ols_model.get_influence().resid_studentized_internal)), s=10, alpha=.35, ax=axes[1, 1])
axes[1, 1].set(title="Escala-localização", xlabel="Ajustados", ylabel="√|resíduos padronizados|")
fig.tight_layout()
fig.savefig(FIGURES / "05_diagnosticos_mqo.png", dpi=180)
plt.show()
display(diagnostics)
display(vif.sort_values("vif", ascending=False))'''))

cells.append(markdown("## 6. Teste final do MQO\n\nAplicamos o ajuste já estimado aos dados de teste. Uma previsão conta como acerto quando o erro absoluto é de até 10% do valor mediano observado. A meta é atingir essa margem em pelo menos 95% das regiões. A taxa a 5% também é mostrada."))
cells.append(code(r'''pred = ols_model.predict(X_res_sm)
if selection["log_alvo"]:
    smearing = np.exp(ols_model.resid).mean()
    pred = np.exp(pred) * smearing
absolute_error = (y_res - pred).abs()
assert y_res.gt(0).all(), "O erro relativo exige valores observados positivos."
relative_error = absolute_error / y_res
within_five_percent = relative_error.le(.05)
within_ten_percent = relative_error.le(.10)
validation = pd.DataFrame([{
    "modelo": "MQO múltiplo",
    "rmse": root_mean_squared_error(y_res, pred),
    "mae": mean_absolute_error(y_res, pred),
    "r2": r2_score(y_res, pred),
    "pct_erro_ate_25_mil_usd": 100 * absolute_error.le(.25).mean(),
    "pct_erro_ate_50_mil_usd": 100 * absolute_error.le(.50).mean(),
    "p95_erro_absoluto_usd": 100_000 * absolute_error.quantile(.95, interpolation="higher"),
    "acertos_ate_5_pct": int(within_five_percent.sum()),
    "n_teste": len(y_res),
    "pct_acerto_ate_5_pct": 100 * within_five_percent.mean(),
    "acertos_ate_10_pct": int(within_ten_percent.sum()),
    "pct_acerto_ate_10_pct": 100 * within_ten_percent.mean(),
    "p90_erro_relativo_pct": 100 * relative_error.quantile(.90, interpolation="higher"),
    "p95_erro_relativo_pct": 100 * relative_error.quantile(.95, interpolation="higher"),
}])
validation.to_csv(RESULTS / "02_validacao_reservada.csv", index=False)
display(validation)
cap_results = pd.DataFrame({
    "no_teto": y_res.eq(ceiling), "dentro_de_10_pct": within_ten_percent,
    "erro_absoluto_usd": absolute_error * 100_000,
}).groupby("no_teto").agg(
    n=("dentro_de_10_pct", "size"), taxa_ate_10_pct=("dentro_de_10_pct", "mean"),
    mae_usd=("erro_absoluto_usd", "mean"),
)
cap_results["taxa_ate_10_pct"] *= 100
cap_results.to_csv(RESULTS / "15_desempenho_por_teto.csv")
display(cap_results)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(y_res, pred, s=9, alpha=.35)
lims = [min(y_res.min(), pred.min()), max(y_res.max(), pred.max())]
axes[0].plot(lims, lims, "r--")
price_line = np.array([y_res.min(), y_res.max()])
axes[0].fill_between(price_line, .90 * price_line, 1.10 * price_line,
                     color="#2563eb", alpha=.16, label="Margem de ±10%")
axes[0].legend()
axes[0].set(title="Previsto × observado no teste", xlabel="Observado", ylabel="Previsto")
axes[1].scatter(pred, y_res - pred, s=9, alpha=.35)
axes[1].axhline(0, color="red", linestyle="--")
axes[1].set(title="Resíduos no conjunto de teste", xlabel="Previsto", ylabel="Resíduo")
fig.tight_layout()
fig.savefig(FIGURES / "08_validacao_reservada.png", dpi=180)
plt.show()'''))

cells.append(markdown("## 7. Conclusões"))
cells.append(code(r'''predictors = inference.drop(index="const")
robust_count = int(predictors["p_valor_hc3"].lt(.05).sum())
test = validation.iloc[0]
vif_high = int(vif["vif"].gt(5).sum())
diagnosis = ", ".join(f"{r.teste}: {r.decisao_5pct}" for r in diagnostics.itertuples())
conclusions = f"""# Resultados da regressão linear múltipla

- Ajuste no treino na escala de {response_scale}: R² = {ols_model.rsquared:.4f}, R² ajustado = {ols_model.rsquared_adj:.4f}, SQR = {ols_model.ssr:.2f}, F clássico = {ols_model.fvalue:.2f} (p < 0,001).
- Com HC3, {robust_count} de {len(predictors)} termos têm p < 0,05. As associações de renda e localização dependem da faixa e das interações na equação. Os p-valores são condicionais à especificação selecionada.
- Decisões dos diagnósticos a 5%: {diagnosis}.
- {vif_high} termos têm VIF acima de 5. Potências e interações da mesma coordenada podem ter alta colinearidade, o que limita a interpretação isolada dos coeficientes.
- No teste, RMSE = {test.rmse:.4f}, MAE = {test.mae:.4f} e R² = {test.r2:.4f}. Os erros estão em unidades de US$ 100 mil.
- No teste, {test.pct_erro_ate_25_mil_usd:.1f}% das estimativas ficaram a até US$ 25 mil do valor observado e {test.pct_erro_ate_50_mil_usd:.1f}% ficaram a até US$ 50 mil.
- O percentil 95 do erro absoluto observado no teste foi de US$ {test.p95_erro_absoluto_usd:,.0f}. Esse valor descreve os erros nesta amostra.
- Com tolerância de 10%, o modelo acertou {int(test.acertos_ate_10_pct)} de {int(test.n_teste)} regiões ({test.pct_acerto_ate_10_pct:.1f}%), para uma meta de 95%. Com tolerância de 5%, foram {int(test.acertos_ate_5_pct)} acertos ({test.pct_acerto_ate_5_pct:.1f}%). O percentil 95 do erro relativo observado foi {test.p95_erro_relativo_pct:.1f}%.
- A margem de erro relativo que incluiu 90% dos resultados observados no teste foi {test.p90_erro_relativo_pct:.1f}%. A partição de teste já foi usada em versões anteriores e não orientou a seleção desta revisão.
- O teto do valor observado ({ceiling:g}) concentra {ceiling_pct:.2f}% da base. Os dados são de 1990 e a unidade é o grupo de blocos censitários.
"""
(RESULTS / "08_conclusoes_para_apresentacao.md").write_text(conclusions, encoding="utf-8")
print(conclusions)'''))

for index, cell in enumerate(cells, start=1):
    cell["id"] = f"mqo-{index:02d}"
nb = {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}
Path("projeto_regressao.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("Notebook criado: projeto_regressao.ipynb")
