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

Na ablação espacial, usar os mesmos 30 folds e a especificação anterior como linha de base. Testar a média do log do preço dos vizinhos para k = 5, 10 e 20, o alvo log com retransformação de Duan e as distâncias aos centros urbanos e ao litoral. Para uma linha de treino, excluir seu próprio índice e usar apenas os outros preços do fold de treino. Para validação e teste, usar os preços do treino correspondente. O uso preditivo depende da disponibilidade desses preços para outras regiões.

Na rodada de refinamento, comparar um bloco por vez: médias em k = 3/10/30, média ponderada pela distância, dispersão, renda dos vizinhos, fração no teto, média sem preços no teto, interações com renda e litoral, curvatura por segmentos e remoção de 0,5% por distância de Cook apenas do ajuste no treino. Usar a diferença pareada na taxa de acerto a ±10% e exigir ganho superior a um erro-padrão corrigido pela sobreposição dos folds. Para uma combinação, repetir o critério a cada adição. A correção é um filtro exploratório de estabilidade. Manter preços de referência já conhecidos durante o teste de Cook e avaliar todas as linhas de validação e teste.

Recuperar a contagem de domicílios como `Population / AveOccup` conforme a [definição do scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_california_housing.py), conferindo que o resultado é inteiro e positivo. Testar WLS com essa contagem na ablação. O modelo final deve ser MQO. A unidade observada é um grupo de blocos censitários e o alvo é a mediana do valor dos imóveis. A contagem de domicílios como peso é uma hipótese sobre precisão, avaliada empiricamente.

Calcular distâncias aproximadas em quilômetros por Haversine. A distância ao litoral usa a linha de costa de [Natural Earth 1:50m](https://www.naturalearthdata.com/downloads/50m-physical-vectors/), amostrada em pontos próximos. Guardar a fonte em `data/ne_50m_coastline.geojson`.

## 3. Diagnóstico e validação

| Aspecto | Evidência |
| --- | --- |
| Forma funcional | Resíduos versus ajustados e Ramsey RESET com covariância HC3 |
| Homocedasticidade | Resíduos versus ajustados, escala-localização, Breusch–Pagan e White com os oito preditores originais na regressão auxiliar |
| Normalidade | QQ-plot, histograma dos resíduos e Jarque–Bera |
| Multicolinearidade | VIF e matriz de correlação |

Na ablação, apresentar taxa a ±10%, MAE em dólares e a margem relativa que abrange 90% dos erros, calculada por fold e resumida pela média. Calcular RMSE, MAE e R² nas observações de teste apenas para a especificação escolhida. A meta preditiva é de 95% das previsões na margem de ±10%. Reportar também a taxa a ±5% e separar os resultados de regiões no teto das demais, mantendo todas no teste. A inferência clássica e HC3 é condicional ao ajuste e não elimina possível dependência espacial.

## 4. Conclusões

Interpretar os coeficientes como associações condicionais. Ler os termos de renda e localização em conjunto, pois o efeito estimado depende do ponto da equação. Apoiar cada afirmação nos resultados do MQO, nos diagnósticos ou no teste. Discutir o teto do alvo, a unidade geográfica, o período dos dados e a colinearidade entre potências das coordenadas.

## Entrega e apresentação

- Código reproduzível no Python 3.12. Rodar `python selecionar_especificacao_mqo.py`, `python validar_mqo_espacial.py` e `python refinar_vizinhanca_mqo.py` nessa ordem. Executar as células de `projeto_regressao.ipynb` para ajustar o MQO final.
- Capa e problema (2 min), dados e método (3 min), estimação do MQO (4 min), diagnósticos (4 min) e teste e conclusões (2 min).
- Escopo: um ajuste por MQO, com inferência clássica e robusta sobre os mesmos coeficientes.
