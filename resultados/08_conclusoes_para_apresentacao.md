# Resultados da regressão linear múltipla

- Ajuste no treino: R² = 0.6749, R² ajustado = 0.6746, SQR = 7163.33, F clássico = 2140.38 (p < 0,001).
- Com HC3, termos com coeficiente positivo e p < 0,05: MedInc, HouseAge, log1p_AveBedrms, log1p_Population, Lat_0_Lon_2, Lat_1_Lon_1, Lat_2_Lon_0, Lat_2_Lon_1, Lat_3_Lon_0. Termos com coeficiente negativo e p < 0,05: log1p_AveRooms, log1p_AveOccup, Latitude, Longitude, MedInc_quadrado. Os efeitos de renda e localização dependem dos valores e das interações na equação.
- Decisões dos diagnósticos a 5%: Ramsey RESET: rejeitar H0, Breusch-Pagan: rejeitar H0, Jarque-Bera: rejeitar H0.
- 9 termos têm VIF acima de 5. Potências e interações da mesma coordenada podem ter alta colinearidade, o que limita a interpretação isolada dos coeficientes.
- No teste, RMSE = 0.6685, MAE = 0.4820 e R² = 0.6614. Os erros estão em unidades de US$ 100 mil.
- No teste, 36.1% das estimativas ficaram a até US$ 25 mil do valor observado e 64.3% ficaram a até US$ 50 mil.
- O percentil 95 do erro absoluto observado no teste foi de US$ 139,192. Esse valor descreve os erros nesta amostra.
- O teto do valor observado (5.00001) concentra 4.68% da base. Os dados são de 1990 e a unidade é o grupo de blocos censitários.
