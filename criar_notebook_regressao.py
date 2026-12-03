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
cells.append(markdown("# Regressão Linear Aplicada ao California Housing\n\nNotebook reprodutível; não gera slides."))
cells.append(markdown("## 1. Setup"))
cells.append(code(r'''from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera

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

cells.append(markdown("## 2. Cenário e dados\n\nO alvo é `MedHouseVal`; cada observação representa uma região da Califórnia."))
cells.append(code(r'''df = pd.read_csv(DATA_PATH)
TARGET = "MedHouseVal"
FEATURES = [column for column in df.columns if column != TARGET]
X = df[FEATURES].copy()
y = df[TARGET].copy()

assert len(df) == 20_640, "A base California Housing deveria ter 20.640 linhas."
assert df.isna().sum().sum() == 0, "A base contém valores ausentes."
print(f"n = {len(df):,}; preditores = {len(FEATURES)}")
display(df.describe().T)

ceiling_pct = y.eq(5.0).mean() * 100
fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(y, bins=40, ax=ax, color="#2563eb")
ax.axvline(5.0, color="#dc2626", linestyle="--", label=f"teto 5.0 ({ceiling_pct:.1f}%)")
ax.set(title="Distribuição de MedHouseVal", xlabel="MedHouseVal", ylabel="Frequência")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "01_distribuicao_alvo.png", dpi=180)
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, feature in zip(axes.flat, ["AveRooms", "AveBedrms", "AveOccup", "Population"]):
    sns.boxplot(x=df[feature], ax=ax, color="#93c5fd")
    ax.set_title(feature)
fig.suptitle("Preditores com possíveis outliers", y=1.02)
fig.tight_layout()
fig.savefig(FIGURES / "02_boxplots_preditores.png", dpi=180, bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(df.corr(numeric_only=True), cmap="vlag", center=0, annot=True, fmt=".2f", ax=ax)
ax.set_title("Correlação entre variáveis")
fig.tight_layout()
fig.savefig(FIGURES / "03_correlacao.png", dpi=180)
plt.show()'''))

cells.append(markdown("## 3. Separação estratificada e folds da CV\n\nA parte reservada fica intocada até a validação final."))
cells.append(code(r'''y_bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
X_dev, X_res, y_dev, y_res, bins_dev, _ = train_test_split(
    X, y, y_bins, test_size=0.20, stratify=y_bins, random_state=RANDOM_STATE
)
cv = list(
    RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=RANDOM_STATE)
    .split(X_dev, bins_dev)
)
assert len(cv) == 30

fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(y_dev, bins=40, stat="density", color="#2563eb", alpha=.45, label="desenvolvimento", ax=ax)
sns.histplot(y_res, bins=40, stat="density", color="#f97316", alpha=.45, label="reservada", ax=ax)
ax.set(title="Distribuição do alvo após a separação", xlabel="MedHouseVal")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "04_separacao_estratificada.png", dpi=180)
plt.show()
display(pd.DataFrame({"desenvolvimento": y_dev.describe(), "reservada": y_res.describe()}))'''))

cells.append(markdown("## 4. MQO com inferência estatística"))
cells.append(code(r'''X_dev_sm = sm.add_constant(X_dev, has_constant="add")
ols_model = sm.OLS(y_dev, X_dev_sm).fit()
ols_hc3 = ols_model.get_robustcov_results(cov_type="HC3")
simple_model = sm.OLS(y_dev, sm.add_constant(X_dev[["MedInc"]], has_constant="add")).fit()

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
    "r2": ols_model.rsquared,
    "r2_ajustado": ols_model.rsquared_adj,
    "sqr": ols_model.ssr,
    "f": ols_model.fvalue,
    "p_valor_f": ols_model.f_pvalue,
}])
summary_mqo.to_csv(RESULTS / "04_resumo_mqo.csv", index=False)
partial_f = anova_lm(simple_model, ols_model)
partial_f.to_csv(RESULTS / "05_teste_f_parcial.csv")
display(inference)
display(summary_mqo)
display(partial_f)
equation = " + ".join([f"({coef:.4f})·{name}" for name, coef in ols_model.params.items()])
print("Equação estimada:", equation)'''))

cells.append(markdown("## 5. Diagnóstico e validação dos pressupostos"))
cells.append(code(r'''fitted = ols_model.fittedvalues
residuals = ols_model.resid
bp_lm, bp_pvalue, _, _ = het_breuschpagan(residuals, X_dev_sm)
white_lm, white_pvalue, _, _ = het_white(residuals, X_dev_sm)
reset_result = linear_reset(ols_model, power=2, use_f=True)
jb_stat, jb_pvalue, skew, kurtosis = jarque_bera(residuals)
vif = pd.DataFrame({
    "variavel": FEATURES,
    "vif": [variance_inflation_factor(X_dev_sm.values, index + 1) for index in range(len(FEATURES))],
})
diagnostics = pd.DataFrame([
    {"teste": "Ramsey RESET", "h0": "forma linear adequada", "estatistica": float(reset_result.fvalue), "p_valor": float(reset_result.pvalue)},
    {"teste": "Breusch-Pagan", "h0": "homocedasticidade", "estatistica": bp_lm, "p_valor": bp_pvalue},
    {"teste": "White", "h0": "homocedasticidade", "estatistica": white_lm, "p_valor": white_pvalue},
    {"teste": "Jarque-Bera", "h0": "resíduos normais", "estatistica": jb_stat, "p_valor": jb_pvalue},
])
diagnostics["decisao_5pct"] = np.where(diagnostics["p_valor"] < .05, "rejeitar H0", "não rejeitar H0")
diagnostics.to_csv(RESULTS / "06_diagnosticos_mqo.csv", index=False)
vif.to_csv(RESULTS / "07_vif.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
sns.scatterplot(x=fitted, y=residuals, s=10, alpha=.35, ax=axes[0, 0])
axes[0, 0].axhline(0, color="black", linewidth=1)
axes[0, 0].set(title="Resíduos × ajustados", xlabel="Ajustados", ylabel="Resíduos")
sm.qqplot(residuals, line="45", ax=axes[0, 1])
axes[0, 1].set_title("QQ-plot dos resíduos")
sns.histplot(residuals, bins=40, ax=axes[1, 0], color="#2563eb")
axes[1, 0].set_title("Histograma dos resíduos")
sns.scatterplot(x=fitted, y=np.sqrt(np.abs(residuals)), s=10, alpha=.35, ax=axes[1, 1])
axes[1, 1].set(title="Escala-localização", xlabel="Ajustados", ylabel="√|resíduos|")
fig.tight_layout()
fig.savefig(FIGURES / "05_diagnosticos_mqo.png", dpi=180)
plt.show()
display(diagnostics)
display(vif.sort_values("vif", ascending=False))'''))

cells.append(markdown("## 6. Validação cruzada: tuning e comparação dos modelos"))
cells.append(code(r'''SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}
ridge_alphas = np.logspace(-3, 3, 30)
lasso_alphas = np.logspace(-4, 0, 30)
modelos = {
    "Baseline": DummyRegressor(strategy="mean"),
    "OLS": make_pipeline(StandardScaler(), LinearRegression()),
    "OLS log(Y)": TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), LinearRegression()), func=np.log, inverse_func=np.exp
    ),
    "Ridge": GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": ridge_alphas}, cv=cv, scoring=SCORING, refit="rmse", n_jobs=-1, return_train_score=False),
    "Lasso": GridSearchCV(make_pipeline(StandardScaler(), Lasso(max_iter=20_000)), {"lasso__alpha": lasso_alphas}, cv=cv, scoring=SCORING, refit="rmse", n_jobs=-1, return_train_score=False),
    "Elastic Net": GridSearchCV(make_pipeline(StandardScaler(), ElasticNet(max_iter=20_000)), {"elasticnet__alpha": lasso_alphas, "elasticnet__l1_ratio": [0.2, 0.5, 0.8]}, cv=cv, scoring=SCORING, refit="rmse", n_jobs=-1, return_train_score=False),
    "Polinomial 2 + Ridge": GridSearchCV(make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge()), {"ridge__alpha": ridge_alphas}, cv=cv, scoring=SCORING, refit="rmse", n_jobs=-1, return_train_score=False),
    "Huber": GridSearchCV(make_pipeline(StandardScaler(), HuberRegressor(max_iter=1_000)), {"huberregressor__epsilon": [1.2, 1.35, 1.5, 2.0], "huberregressor__alpha": np.logspace(-4, 0, 10)}, cv=cv, scoring=SCORING, refit="rmse", n_jobs=-1, return_train_score=False),
}

rows, fold_scores, fitted_models = [], {}, {}
for name, model in modelos.items():
    print(f"Avaliando: {name}")
    if isinstance(model, GridSearchCV):
        model.fit(X_dev, y_dev)
        best = model.best_index_
        result = model.cv_results_
        rows.append({
            "modelo": name,
            "rmse_medio": -result["mean_test_rmse"][best], "rmse_dp": result["std_test_rmse"][best],
            "mae_medio": -result["mean_test_mae"][best], "mae_dp": result["std_test_mae"][best],
            "r2_medio": result["mean_test_r2"][best], "r2_dp": result["std_test_r2"][best],
            "hiperparametros": str(model.best_params_),
        })
        fold_scores[name] = -cross_validate(model.best_estimator_, X_dev, y_dev, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)["test_score"]
        fitted_models[name] = model.best_estimator_
    else:
        scores = cross_validate(model, X_dev, y_dev, cv=cv, scoring=SCORING, n_jobs=-1)
        rows.append({"modelo": name, "rmse_medio": -scores["test_rmse"].mean(), "rmse_dp": scores["test_rmse"].std(), "mae_medio": -scores["test_mae"].mean(), "mae_dp": scores["test_mae"].std(), "r2_medio": scores["test_r2"].mean(), "r2_dp": scores["test_r2"].std(), "hiperparametros": "—"})
        fold_scores[name] = -scores["test_rmse"]
        fitted_models[name] = model

cv_summary = pd.DataFrame(rows).sort_values("rmse_medio").reset_index(drop=True)
cv_summary.to_csv(RESULTS / "01_resumo_modelos_cv.csv", index=False)
display(cv_summary)

fold_frame = pd.DataFrame(fold_scores)
fig, ax = plt.subplots(figsize=(12, 6))
sns.boxplot(data=fold_frame, ax=ax, color="#93c5fd")
ax.set(title="RMSE por fold e modelo", ylabel="RMSE", xlabel="Modelo")
ax.tick_params(axis="x", rotation=35)
fig.tight_layout()
fig.savefig(FIGURES / "07_cv_rmse_modelos.png", dpi=180)
plt.show()'''))

cells.append(markdown("## 7. Validação final na parte reservada"))
cells.append(code(r'''best_name = cv_summary.loc[0, "modelo"]
one_se_threshold = cv_summary.loc[0, "rmse_medio"] + cv_summary.loc[0, "rmse_dp"]
eligible = cv_summary[cv_summary["rmse_medio"] <= one_se_threshold]
print(f"Melhor RMSE médio: {best_name}. Modelos dentro de 1 DP: {eligible['modelo'].tolist()}")

reference_names = list(dict.fromkeys([best_name, "OLS", "Baseline"]))
validation_rows, predictions = [], {}
for name in reference_names:
    model = fitted_models[name]
    model.fit(X_dev, y_dev)
    pred = model.predict(X_res)
    predictions[name] = pred
    validation_rows.append({"modelo": name, "rmse": mean_squared_error(y_res, pred, squared=False), "mae": mean_absolute_error(y_res, pred), "r2": r2_score(y_res, pred)})

validation = pd.DataFrame(validation_rows).sort_values("rmse")
validation.to_csv(RESULTS / "02_validacao_reservada.csv", index=False)
display(validation)

best_pred = predictions[best_name]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(y_res, best_pred, s=9, alpha=.35)
lims = [min(y_res.min(), best_pred.min()), max(y_res.max(), best_pred.max())]
axes[0].plot(lims, lims, "r--")
axes[0].set(title=f"Previsto × observado — {best_name}", xlabel="Observado", ylabel="Previsto")
axes[1].scatter(best_pred, y_res - best_pred, s=9, alpha=.35)
axes[1].axhline(0, color="red", linestyle="--")
axes[1].set(title="Resíduos na parte reservada", xlabel="Previsto", ylabel="Resíduo")
fig.tight_layout()
fig.savefig(FIGURES / "08_validacao_reservada.png", dpi=180)
plt.show()

ceiling_mask = y_res.ne(5.0)
if ceiling_mask.any():
    print("RMSE sem teto 5.0:", mean_squared_error(y_res[ceiling_mask], best_pred[ceiling_mask], squared=False))'''))

cells.append(markdown("## 8. Conclusões\n\nAs conclusões abaixo são geradas apenas a partir dos resultados salvos."))
cells.append(code(r'''significant = inference.drop(index="const").query("p_valor < 0.05").sort_values("p_valor")
conclusions = f"""# Resultados para apresentação\n\n- Teto em MedHouseVal = 5.0: {ceiling_pct:.2f}% da base.\n- MQO: R² = {ols_model.rsquared:.4f}; R² ajustado = {ols_model.rsquared_adj:.4f}; F = {ols_model.fvalue:.2f}; p(F) = {ols_model.f_pvalue:.3g}.\n- Melhor RMSE na CV: {best_name} ({cv_summary.loc[0, 'rmse_medio']:.4f} ± {cv_summary.loc[0, 'rmse_dp']:.4f}).\n- Melhor RMSE na parte reservada: {validation.iloc[0]['modelo']} ({validation.iloc[0]['rmse']:.4f}).\n- Diagnósticos: consultar `resultados/06_diagnosticos_mqo.csv` e VIF em `resultados/07_vif.csv`.\n- Coeficientes significativos do MQO: {', '.join(significant.index)}.\n\nLimitações: teto em 5.0, pressupostos avaliados nos diagnósticos, dados de 1990 e unidade de análise regional.\n"""
(RESULTS / "08_conclusoes_para_apresentacao.md").write_text(conclusions, encoding="utf-8")
print(conclusions)'''))

nb = {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}
Path("projeto_regressao.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("Notebook criado: projeto_regressao.ipynb")
