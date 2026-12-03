# Resultados da regressão linear múltipla

- Ajuste no treino: R² = 0.6116, R² ajustado = 0.6114, SQR = 8557.78, F clássico = 3248.83 (p < 0,001).
- Com HC3, associações positivas significativas a 5%: MedInc, HouseAge, AveBedrms. Associações negativas: AveRooms, Latitude, Longitude. Essas associações mantêm os demais preditores constantes. Para AveOccup, p clássico = 1.61e-07 e p HC3 = 0.380.
- RESET indicou forma funcional incompleta. Breusch–Pagan e White indicaram heterocedasticidade. Jarque–Bera rejeitou normalidade. Todos com p < 0,001.
- Preditores com VIF acima de 5: AveRooms (6.95), AveBedrms (5.53), Latitude (9.43), Longitude (9.07).
- No teste, RMSE = 0.7428, MAE = 0.5364 e R² = 0.5820. Os erros estão em unidades de US$ 100 mil.
- O teto do valor observado (5.00001) concentra 4.68% da base. Os dados são de 1990 e a unidade é o grupo de blocos censitários.
