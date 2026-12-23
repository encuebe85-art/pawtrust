# PawTrust - calificacion de confianza final

Escenario base, 6% de fraude, seis tipos. 5 semillas; validacion cruzada agrupada por rescatista. Promedio y [minimo - maximo].

| Modelo | PR-AUC | Fraude capturado en el 5% | Honestos marcados: cuentas nuevas | Honestos marcados: cuentas establecidas |
|---|---|---|---|---|
| Lista de verificacion | 0.710 [0.685 - 0.728] | 61% | 6.7% | 1.0% |
| Regresion logistica (todas las senales) | 0.814 [0.768 - 0.846] | 70% | 11.0% | 0.1% |
| Regresion logistica sin antiguedad de cuenta | 0.767 [0.728 - 0.793] | 65% | 2.4% | 1.1% |
| LightGBM (todas las senales) | 0.811 [0.764 - 0.841] | 70% | 10.1% | 0.1% |

LightGBM supera a la regresion logistica en el 40% de las semillas.

Fraude capturado en el 5% revisado, por tipo:

| Tipo | Lista de verificacion | Regresion logistica (todas las senales) | Regresion logistica sin antiguedad de cuenta | LightGBM (todas las senales) |
|---|---|---|---|---|
| account_change | 25% | 44% | 35% | 26% |
| inflated_goal | 89% | 83% | 83% | 95% |
| ngo_impersonation | 91% | 92% | 91% | 95% |
| no_closing_docs | 52% | 63% | 48% | 61% |
| recycled_photo | 71% | 86% | 84% | 87% |
| sophisticated | 8% | 32% | 34% | 26% |

## Modelo elegido: regresion logistica sin antiguedad de cuenta

Senales con mas peso (promedio del valor absoluto de su aporte):

| Senal | Peso |
|---|---|
| individual rescuer or shelter | 1.634 |
| name resembles an established shelter | 1.363 |
| donations go to the clinic or a verified account | 0.542 |
| goal compared with this clinic's typical price | 0.457 |
| completeness of the case file | 0.453 |
| severity of the condition | 0.438 |
| rescuer's identity verified | 0.271 |
| share of the goal raised in the first week | 0.268 |
| age of the animal | 0.261 |
| species | 0.216 |
| vet diagnosis provided | 0.211 |
| number of donations in the first week | 0.164 |

Razones que veria el moderador en los casos de mayor riesgo:

- Caso K01469 (calificacion 0/100; tipo real: recycled_photo): photo already used by another rescuer; case file only 50% complete; donations go to a personal account
- Caso K02849 (calificacion 0/100; tipo real: recycled_photo): photo already used by another rescuer; donations go to a personal account; individual rescuer or shelter
- Caso K01455 (calificacion 0/100; tipo real: recycled_photo): photo already used by another rescuer; case file only 50% complete; donations go to a personal account
- El rescatista nuevo honesto con mayor riesgo (caso K02474) obtiene 4/100.

Honestos marcados: porcentaje de casos legitimos que caen en el 5% revisado.
Calificacion: 100 menos el percentil de riesgo del caso entre todas las campanas.
Limite: los fraudes son simulados.
