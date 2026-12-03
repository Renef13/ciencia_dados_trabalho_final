# Plano de regressão linear múltipla — California Housing

O trabalho segue as quatro etapas obrigatórias de [Avaliação Final](avaliacao_final.pdf). O modelo único é uma regressão linear múltipla com intercepto, estimada por Mínimos Quadrados Ordinários (MQO). A apresentação foi planejada para 15 minutos.

## 1. Cenário e dados

Investigar a associação entre características das regiões da Califórnia e o valor mediano dos imóveis. Reutilizar `data/california_housing.csv`, derivado do censo dos EUA de 1990. Cada uma das 20.640 observações é um grupo de blocos censitários.

- Resposta (Y): `MedHouseVal`, valor mediano dos imóveis, em unidades de US$ 100 mil.
- Preditores: `MedInc` (renda mediana), `HouseAge` (idade mediana dos imóveis), `AveRooms` e `AveBedrms` (cômodos e dormitórios médios por domicílio), `Population` (população), `AveOccup` (ocupação média), `Latitude` e `Longitude` (coordenadas).
- Descrever a distribuição do alvo, o limite superior e a relação entre o valor mediano observado e quatro preditores em gráficos de concentração. Manter a divisão estratificada já usada, com 16.512 observações de treino e 4.128 de teste (80/20, semente 42). Os decis do alvo orientam a divisão.

## 2. Modelagem e estimação

Ajustar uma única regressão no conjunto de treino, com intercepto e termos derivados dos oito preditores. Usar log(1 + x) para cômodos, dormitórios, população e ocupação, adicionar um termo quadrático de renda e termos de localização até grau três. Os termos permitem curvaturas e os coeficientes são estimados por MQO. Apresentar a equação estimada, a tabela de coeficientes com erros-padrão, estatísticas t, p-valores e IC de 95%, além de R², R² ajustado, SQR e teste F global. Comparar os p-valores clássicos e robustos HC3 do mesmo ajuste.

A revisão da equação foi motivada pelo diagnóstico RESET. Selecionar os termos por validação cruzada com 10 folds estratificados e três repetições nos 80% de treino. Avaliar diferentes resoluções geográficas e a contribuição de termos quadráticos e interações das características das moradias. Os centros geográficos são estimados pelas coordenadas de cada fold de treino. Escolher pela maior taxa de previsões com erro de até 10%, com menor MAE como desempate, e reajustar a especificação escolhida em todo o treino. O teste 80/20 já havia sido usado para avaliar a versão inicial. A reavaliação no mesmo teste permite comparar o erro com a versão anterior.

## 3. Diagnóstico e validação

| Aspecto | Evidência |
| --- | --- |
| Forma funcional | Resíduos versus ajustados e Ramsey RESET com covariância HC3 |
| Homocedasticidade | Resíduos versus ajustados, escala-localização, Breusch–Pagan e White com os oito preditores originais na regressão auxiliar |
| Normalidade | QQ-plot, histograma dos resíduos e Jarque–Bera |
| Multicolinearidade | VIF e matriz de correlação |

Calcular RMSE, MAE e R² do MQO nas observações de teste, depois de concluir o ajuste. A meta preditiva é ter pelo menos 95% das previsões com erro absoluto de até 10% do valor observado. Reportar as taxas com margens de 10% e 5%. Relatar também a fração de previsões com erro absoluto de até US$ 25 mil e US$ 50 mil e os percentis 95 do erro absoluto e do erro relativo. Mostrar valores previstos versus observados, a faixa de ±10% e os resíduos no teste.

## 4. Conclusões

Interpretar os coeficientes como associações condicionais. Ler os termos de renda e localização em conjunto, pois o efeito estimado depende do ponto da equação. Apoiar cada afirmação nos resultados do MQO, nos diagnósticos ou no teste. Discutir o teto do alvo, a unidade geográfica, o período dos dados e a colinearidade entre potências das coordenadas.

## Entrega e apresentação

- Código reproduzível no Python 3.12. Rodar `python selecionar_especificacao_mqo.py` para refazer a seleção e executar as células de `projeto_regressao.ipynb` para ajustar a especificação escolhida e gerar as figuras e tabelas.
- Capa e problema (2 min), dados e método (3 min), estimação do MQO (4 min), diagnósticos (4 min) e teste e conclusões (2 min).
- Escopo: um ajuste por MQO, com inferência clássica e robusta sobre os mesmos coeficientes.
