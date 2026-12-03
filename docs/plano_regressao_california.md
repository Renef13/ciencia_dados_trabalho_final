# Plano de regressão linear múltipla — California Housing

O trabalho segue as quatro etapas obrigatórias de [Avaliação Final](avaliacao_final.pdf). O modelo único é uma regressão linear múltipla com intercepto, estimada por Mínimos Quadrados Ordinários (MQO). A apresentação foi planejada para 15 minutos.

## 1. Cenário e dados

Investigar a associação entre características das regiões da Califórnia e o valor mediano dos imóveis. Reutilizar `data/california_housing.csv`, derivado do censo dos EUA de 1990. Cada uma das 20.640 observações é um grupo de blocos censitários.

- Resposta (Y): `MedHouseVal`, valor mediano dos imóveis, em unidades de US$ 100 mil.
- Preditores: `MedInc` (renda mediana), `HouseAge` (idade mediana dos imóveis), `AveRooms` e `AveBedrms` (cômodos e dormitórios médios por domicílio), `Population` (população), `AveOccup` (ocupação média), `Latitude` e `Longitude` (coordenadas).
- Descrever a distribuição do alvo, o limite superior e a relação entre o valor mediano observado e quatro preditores em gráficos de concentração. Manter a divisão estratificada já usada, com 16.512 observações de treino e 4.128 de teste (80/20, semente 42). Os decis do alvo orientam a divisão.

## 2. Modelagem e estimação

Ajustar uma única regressão no conjunto de treino, com intercepto e termos derivados dos oito preditores. Usar log(1 + x) para cômodos, dormitórios, população e ocupação, adicionar um termo quadrático de renda e termos de localização até grau três. Os termos permitem curvaturas e os coeficientes são estimados por MQO. Apresentar a equação estimada, a tabela de coeficientes com erros-padrão, estatísticas t, p-valores e IC de 95%, além de R², R² ajustado, SQR e teste F global. Comparar os p-valores clássicos e robustos HC3 do mesmo ajuste.

A revisão da equação foi motivada pelo teste RESET da especificação inicial. Em cinco folds internos ao conjunto de treino, a revisão reduziu MAE e RMSE em todos os folds. O teste 80/20 já havia sido usado para avaliar a versão inicial. A reavaliação no mesmo teste permite comparar o erro com a versão anterior, sem constituir uma validação em uma amostra inédita para o projeto.

## 3. Diagnóstico e validação

| Aspecto | Evidência |
| --- | --- |
| Forma funcional | Resíduos versus ajustados e Ramsey RESET |
| Homocedasticidade | Resíduos versus ajustados, escala-localização e Breusch–Pagan |
| Normalidade | QQ-plot, histograma dos resíduos e Jarque–Bera |
| Multicolinearidade | VIF e matriz de correlação |

Calcular RMSE, MAE e R² do MQO nas observações de teste, depois de concluir o ajuste. Relatar também a fração de previsões com erro absoluto de até US$ 25 mil e US$ 50 mil e o percentil 95 do erro absoluto observado. Mostrar valores previstos versus observados e resíduos no teste.

## 4. Conclusões

Interpretar os coeficientes como associações condicionais. Ler os termos de renda e localização em conjunto, pois o efeito estimado depende do ponto da equação. Apoiar cada afirmação nos resultados do MQO, nos diagnósticos ou no teste. Discutir o teto do alvo, a unidade geográfica, o período dos dados e a colinearidade entre potências das coordenadas.

## Entrega e apresentação

- Código reproduzível em `projeto_regressao.ipynb`, no Python 3.12, com figuras e tabelas em `figuras/` e `resultados/`.
- Capa e problema (2 min), dados e método (3 min), estimação do MQO (4 min), diagnósticos (4 min) e teste e conclusões (2 min).
- Escopo: um ajuste por MQO, com inferência clássica e robusta sobre os mesmos coeficientes.
