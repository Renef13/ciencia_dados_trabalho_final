# Plano de Implementação: Regressão Linear Aplicada ao California Housing

**Formato:** um único Jupyter Notebook (`projeto_regressao.ipynb`), reproduzível, com `RANDOM_STATE = 42`.
**Prazo:** apresentação em 03/12. Prioridades: **P1** = obrigatório, **P2** = se der tempo.
**Validação:** **validação cruzada estratificada** na parte de desenvolvimento da base; uma parte separada fica **reservada** para a validação final dos modelos.

---

## 0. Decisões de projeto

| Decisão | Escolha | Motivo |
|---|---|---|
| Problema | Prever/explicar `MedHouseVal` (Y) com as 8 variáveis (X₁…X₈) | Regressão múltipla. A unidade é a região, não o imóvel. |
| Divisão da base | **80% desenvolvimento** (CV, tuning, inferência) e **20% reservada** (validação final) | A base toda não entra na CV, porque uma parte precisa ficar intocada para validar depois. |
| Estratificação | **Quantis de Y** (`pd.qcut(y, q=10, labels=False, duplicates="drop")`) | Y é contínua e assimétrica, com teto em 5.0. Os bins servem **só** para dividir e montar os folds (nunca viram variável). |
| Validação cruzada | `StratifiedKFold` com **10 folds**, **repetido 3 vezes**, só na parte de desenvolvimento | Estimativa estável do desempenho e base para escolher modelo e hiperparâmetros. |
| Mesmos folds | Sim, para todos os modelos | Comparação pareada e justa. |
| Ajuste de hiperparâmetros | `GridSearchCV` com esses folds, só na parte de desenvolvimento | A parte reservada não participa de nenhuma escolha. |
| Pré-processamento | `StandardScaler` **dentro do `Pipeline`** | Evita vazamento entre folds; obrigatório para modelos penalizados. |
| Inferência (t, F, R², SQR) | `statsmodels`, ajustado na **parte de desenvolvimento** | A parte reservada continua intocada. O `sklearn` não fornece t e F. |
| Métrica principal | RMSE (também MAE e R²), **sempre na escala original de Y** | Comparabilidade entre modelos. |
| Escolha do modelo final | Menor RMSE médio na CV; empate pelo modelo mais simples (regra do 1 desvio-padrão) | Parcimônia. |
| Validação final | Modelo(s) reajustado(s) em todo o desenvolvimento e avaliado(s) **uma única vez** na parte reservada | Estimativa honesta de generalização. |

> A proporção 80/20 pode ser alterada em um único parâmetro (`test_size`), caso o professor peça outra.

---

## 1. Modelos (todos lineares nos parâmetros)

| # | Modelo | Implementação | Hiperparâmetros (grade) | Por que está aqui |
|---|---|---|---|---|
| 1 | **Baseline** (média de Y) | `DummyRegressor` | n/a | Piso de desempenho. |
| 2 | **Regressão Linear MQO** | `statsmodels.OLS` (inferência) e `LinearRegression` (CV) | nenhum | Exigido pelo enunciado: β̂, t, F, R², R² aj., SQR. |
| 3 | **MQO com log(Y)** | `TransformedTargetRegressor(LinearRegression, func=np.log, inverse_func=np.exp)` | nenhum | Trata assimetria e heterocedasticidade esperadas. |
| 4 | **Ridge** (L2) | `Ridge` | `alpha` ∈ logspace(-3, 3, 30) | Trata multicolinearidade (VIF alto). |
| 5 | **Lasso** (L1) | `Lasso` | `alpha` ∈ logspace(-4, 0, 30) | Seleção de variáveis. |
| 6 | **Elastic Net** (L1 + L2) | `ElasticNet` | `alpha` × `l1_ratio` ∈ {0.2, 0.5, 0.8} | Combina os dois efeitos. |
| 7 | **Regressão Polinomial grau 2 + Ridge** | `PolynomialFeatures(2)` + `Ridge` | `alpha` | Trata não linearidade (RESET) e continua linear nos β. |
| 8 | **Regressão Robusta (Huber)** | `HuberRegressor` | `epsilon` ∈ {1.2, 1.35, 1.5, 2.0}, `alpha` | Reduz a influência de outliers e do teto em 5.0. |

**Regra de coerência:** cada modelo corresponde a um problema que os diagnósticos devem apontar (multicolinearidade → Ridge; não linearidade → polinomial; outliers → Huber; heterocedasticidade e assimetria → log(Y); variáveis irrelevantes → Lasso). A justificativa na apresentação vem dos testes, não de suposição.

---

## 2. Estrutura do notebook (seção por seção)

### Seção 1: Setup (P1)
Imports, `RANDOM_STATE = 42`, pastas `dados/` e `figuras/`.

### Seção 2: Cenário e dados (P1, Etapa 1)
- `fetch_california_housing(as_frame=True)`; salvar `dados/california.csv`.
- Markdown: problema, Y, X₁…X₈, n = 20.640.
- EDA curta: `describe()`, nulos, histograma de Y (quantificar a % de registros no **teto 5.0**), boxplots dos preditores com outliers (`AveRooms`, `AveBedrms`, `AveOccup`, `Population`), heatmap de correlação.
- A EDA deve ser feita **antes de separar** só para descrição geral; decisões de modelagem usam apenas a parte de desenvolvimento.

### Seção 3: Separação estratificada e folds da CV (P1)
```python
y_bins = pd.qcut(y, q=10, labels=False, duplicates="drop")

X_dev, X_res, y_dev, y_res, bins_dev, _ = train_test_split(
    X, y, y_bins, test_size=0.20, stratify=y_bins, random_state=RANDOM_STATE)

cv = list(RepeatedStratifiedKFold(n_splits=10, n_repeats=3,
                                  random_state=RANDOM_STATE).split(X_dev, bins_dev))
```
- `X_res` e `y_res` ficam guardados e **não são tocados** até a Seção 7.
- Conferir que a distribuição de Y é parecida entre desenvolvimento e reservada (histogramas sobrepostos e `describe()`).

### Seção 4: MQO com inferência estatística (P1, Etapa 2)
Na parte de desenvolvimento, com `statsmodels`:
- tabela com β̂ⱼ, erro-padrão, t, p-valor e IC 95%;
- R², R² ajustado, **SQR** (`model.ssr`), estatística F e p-valor;
- equação estimada;
- comparação com a regressão simples (só `MedInc`) via **teste F parcial** (`anova_lm`).

### Seção 5: Diagnóstico e validação dos pressupostos (P1, Etapa 3)
Aplicado aos resíduos do MQO da Seção 4:

| Pressuposto | Gráfico | Teste |
|---|---|---|
| Linearidade | Resíduos × ajustados; resíduos × cada X | RESET de Ramsey |
| Homocedasticidade | Resíduos × ajustados; escala-localização | Breusch-Pagan e White |
| Normalidade | QQ-plot; histograma | Jarque-Bera (e assimetria/curtose) |
| Multicolinearidade | Heatmap de correlação | **VIF** (> 5 atenção; > 10 problema) |
| Influência (P2) | Distância de Cook e alavancagem | Contagem de pontos influentes |

Cada teste termina com uma linha: **H₀, estatística, p-valor, decisão**. Também comparar os p-valores clássicos com os robustos (`cov_type="HC3"`).

### Seção 6: Validação cruzada: tuning e comparação dos modelos (P1)
```python
modelos = {
  "Baseline": DummyRegressor(),
  "OLS": make_pipeline(StandardScaler(), LinearRegression()),
  "OLS log(Y)": TransformedTargetRegressor(make_pipeline(StandardScaler(), LinearRegression()),
                                           func=np.log, inverse_func=np.exp),
  "Ridge": GridSearchCV(make_pipeline(StandardScaler(), Ridge()), grade_ridge,
                        cv=cv, scoring="neg_root_mean_squared_error"),
  # Lasso, ElasticNet, Poly2+Ridge, Huber: mesmo padrão
}
```
- Para cada modelo: ajustar **só na parte de desenvolvimento**; registrar o melhor hiperparâmetro e RMSE, MAE e R² médios (± desvio entre folds) na CV.
- Para os modelos sem hiperparâmetro, usar `cross_validate` com os mesmos folds.
- Saídas: tabela comparativa, boxplot do RMSE por fold e por modelo, caminho de regularização (Ridge e Lasso), comparação dos coeficientes entre OLS, Ridge, Lasso e Elastic Net.
- **Escolha do modelo final** pelo critério da Seção 0.

### Seção 7: Validação final na parte reservada (P1)
- Reajustar o(s) modelo(s) escolhido(s) em **todo o conjunto de desenvolvimento**.
- Avaliar **uma única vez** na parte reservada: RMSE, MAE e R², na escala original.
- Gráfico previsto × observado e resíduos na parte reservada.
- Comparar RMSE da CV × RMSE na parte reservada (checagem de sobreajuste).
- Para dar mais robustez, avaliar na parte reservada também o MQO e o Baseline, como referência.
- Análise de sensibilidade (P2): RMSE na parte reservada **excluindo** as linhas com Y = 5.0.

### Seção 8: Conclusões estritamente baseadas nos resultados (P1, Etapa 4)
Roteiro de redação com os números do notebook:
1. Coeficientes significativos (p < 0,05) do MQO e seus sinais, **como associação**.
2. R², R² ajustado e teste F global.
3. Pressupostos violados (teste e p-valor) e o que cada modelo corretivo mudou.
4. Ranking dos modelos na CV (média ± desvio) e desempenho na validação final.
5. Variáveis zeradas ou reduzidas por Lasso e Elastic Net, descritas apenas como resultado do ajuste.
6. Limitações que vêm dos diagnósticos: teto em 5.0, heterocedasticidade, colinearidade, dados de 1990 e unidade = região.

**Permitido:** "associação positiva e significativa (p = ...), mantendo as demais constantes."
**Proibido:** causalidade, explicações de mercado imobiliário externas aos dados e qualquer afirmação sem número correspondente.

> **Aviso metodológico:** testes t e F e p-valores clássicos valem apenas para o MQO. Para Ridge, Lasso, Elastic Net e Huber, a comparação é por **desempenho preditivo** e comportamento dos coeficientes, sem p-valores.

---

## 3. Apresentação (8 a 10 slides)
1. Problema e objetivo
2. Dados (Y, X, n, teto de 5.0, unidade de observação)
3. Estratégia: 80/20 estratificado, CV 10-fold (×3) no desenvolvimento e parte reservada para validação
4. MQO: equação estimada e tabela (β̂, t, p, R², R² aj., SQR, F)
5. Diagnóstico: linearidade e homocedasticidade
6. Diagnóstico: normalidade e VIF
7. Modelos testados e por que cada um (ligação diagnóstico → modelo)
8. Comparação na CV (tabela e boxplot)
9. Validação final na parte reservada
10. Conclusões e limitações

## 4. Ordem de execução (hoje)
1. Seções 1 a 3 (setup, EDA, separação e folds).
2. Seções 4 e 5 (MQO e diagnóstico).
3. Seção 6 (começar pelos modelos rápidos e deixar polinomial e Huber por último).
4. Seção 7 (validação final), Seção 8 e slides.
5. Se sobrar tempo: Cook e análise de sensibilidade.

## 5. Checklist
- [ ] A parte reservada não foi usada em nenhuma decisão (nem tuning, nem escolha do modelo, nem diagnóstico).
- [ ] CV e `GridSearchCV` rodam **somente** na parte de desenvolvimento.
- [ ] `StandardScaler` está dentro do `Pipeline` (sem vazamento).
- [ ] Bins de estratificação usados apenas para dividir e montar os folds.
- [ ] Todos os modelos usam os mesmos folds e a mesma métrica, na escala original de Y.
- [ ] Toda conclusão tem um número do notebook por trás.
- [ ] `Restart & Run All` roda sem erro.
