# Resultados da regressão linear múltipla

- Ajuste no treino: R² = 0.7938, R² ajustado = 0.7917, SQR = 4544.02, F clássico = 376.73 (p < 0,001).
- Com HC3, 107 de 167 termos têm p < 0,05. As associações de renda e localização dependem da faixa e das interações na equação. Os p-valores são condicionais à especificação selecionada.
- Decisões dos diagnósticos a 5%: Ramsey RESET (HC3): rejeitar H0, Breusch-Pagan: rejeitar H0, White (preditores de origem): rejeitar H0, Jarque-Bera: rejeitar H0.
- 55 termos têm VIF acima de 5. Potências e interações da mesma coordenada podem ter alta colinearidade, o que limita a interpretação isolada dos coeficientes.
- No teste, RMSE = 0.5446, MAE = 0.3755 e R² = 0.7753. Os erros estão em unidades de US$ 100 mil.
- No teste, 47.6% das estimativas ficaram a até US$ 25 mil do valor observado e 76.1% ficaram a até US$ 50 mil.
- O percentil 95 do erro absoluto observado no teste foi de US$ 114,562. Esse valor descreve os erros nesta amostra.
- Com tolerância de 10%, o modelo acertou 1465 de 4128 regiões (35.5%), para uma meta de 95%. Com tolerância de 5%, foram 783 acertos (19.0%). O percentil 95 do erro relativo observado foi 57.2%.
- O teto do valor observado (5.00001) concentra 4.68% da base. Os dados são de 1990 e a unidade é o grupo de blocos censitários.
