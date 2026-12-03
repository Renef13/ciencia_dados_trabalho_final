# Resultados da regressão linear múltipla

- Ajuste no treino na escala de log do valor mediano: R² = 0.8956, R² ajustado = 0.8944, SQR = 545.76, F clássico = 741.42 (p < 0,001).
- Com HC3, 70 de 188 termos têm p < 0,05. As associações de renda e localização dependem da faixa e das interações na equação. Os p-valores são condicionais à especificação selecionada.
- Decisões dos diagnósticos a 5%: Ramsey RESET (HC3): rejeitar H0, Breusch-Pagan: rejeitar H0, White (preditores de origem): rejeitar H0, Jarque-Bera: rejeitar H0.
- 83 termos têm VIF acima de 5. Potências e interações da mesma coordenada podem ter alta colinearidade, o que limita a interpretação isolada dos coeficientes.
- No teste, RMSE = 0.4365, MAE = 0.2767 e R² = 0.8556. Os erros estão em unidades de US$ 100 mil.
- No teste, 64.2% das estimativas ficaram a até US$ 25 mil do valor observado e 84.9% ficaram a até US$ 50 mil.
- O percentil 95 do erro absoluto observado no teste foi de US$ 89,997. Esse valor descreve os erros nesta amostra.
- Com tolerância de 10%, o modelo acertou 2075 de 4128 regiões (50.3%), para uma meta de 95%. Com tolerância de 5%, foram 1118 acertos (27.1%). O percentil 95 do erro relativo observado foi 40.0%.
- A margem de erro relativo que incluiu 90% dos resultados observados no teste foi 29.5%. A partição de teste já foi usada em versões anteriores e não orientou a seleção desta revisão.
- O teto do valor observado (5.00001) concentra 4.68% da base. Os dados são de 1990 e a unidade é o grupo de blocos censitários.
